// YOLO26 object detection node for ROS 2 Humble (x86 + NVIDIA Jetson)
// Inference: ONNX Runtime with TensorRT / CUDA / CPU providers (automatic fallback chain)
//
// One model per run, selected by `active_model` from a profile list in the YAML config.
//
// Supported ONNX output layouts (auto-detected from the output shape):
//   - end-to-end / NMS-free (default Ultralytics YOLO26 export): [1, 300, 6] -> x1,y1,x2,y2,conf,class
//   - raw (export with end2end=False):                          [1, 4+nc, A] -> cx,cy,w,h,class scores

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <regex>
#include <string>
#include <vector>

#include <cv_bridge/cv_bridge.h>
#include <onnxruntime_cxx_api.h>
#include <opencv2/dnn.hpp>
#include <opencv2/opencv.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <vision_msgs/msg/detection2_d_array.hpp>

class Yolo26Node : public rclcpp::Node
{
public:
  Yolo26Node() : Node("yolo26_node"), env_(ORT_LOGGING_LEVEL_WARNING, "yolo26")
  {
    // ---- Global parameters ----
    active_model_ = declare_parameter<std::string>("active_model", "");
    publish_annotated_ = declare_parameter<bool>("publish_annotated", true);

    if (active_model_.empty()) {
      throw std::runtime_error("Parameter 'active_model' must name a profile under 'models:'");
    }

    // ---- Per-model profile: models.<active_model>.<key> ----
    model_path_ = profile<std::string>("model_path", "");
    classes_path_ = profile<std::string>("classes_path", "");
    provider_ = profile<std::string>("provider", "cuda");  // cpu | cuda | tensorrt
    device_id_ = profile<int>("device_id", 0);
    trt_fp16_ = profile<bool>("trt_fp16", true);
    trt_cache_path_ = profile<std::string>("trt_cache_path", "");
    conf_threshold_ = profile<double>("conf_threshold", 0.25);
    nms_threshold_ = profile<double>("nms_threshold", 0.45);  // raw exports only
    num_threads_ = profile<int>("num_threads", 0);
    input_width_ = profile<int>("input_width", 640);    // only used for dynamic-shape models
    input_height_ = profile<int>("input_height", 640);  // only used for dynamic-shape models

    std::transform(provider_.begin(), provider_.end(), provider_.begin(), ::tolower);
    if (provider_ != "cpu" && provider_ != "cuda" && provider_ != "tensorrt") {
      throw std::runtime_error("provider must be one of: cpu, cuda, tensorrt (got '" + provider_ + "')");
    }
    if (model_path_.empty()) {
      throw std::runtime_error(
        "No model_path for profile '" + active_model_ +
        "'. Check that 'active_model' matches a profile name under 'models:' in the YAML.");
    }

    init_session();  // also loads class names (needs the session for ONNX metadata)

    detections_pub_ = create_publisher<vision_msgs::msg::Detection2DArray>("detections", 10);
    annotated_pub_ = create_publisher<sensor_msgs::msg::Image>("image_annotated", 10);
    image_sub_ = create_subscription<sensor_msgs::msg::Image>(
      "/camera/image_raw", rclcpp::SensorDataQoS(),
      std::bind(&Yolo26Node::image_callback, this, std::placeholders::_1));

    RCLCPP_INFO(get_logger(),
                "Profile '%s' ready: %s | input %dx%d | provider requested=%s active=%s | %zu classes",
                active_model_.c_str(), model_path_.c_str(), input_width_, input_height_,
                provider_.c_str(), active_provider_.c_str(), class_names_.size());
  }

private:
  struct Detection
  {
    int class_id;
    float confidence;
    cv::Rect box;
  };

  struct Letterbox
  {
    float scale;
    float pad_x;
    float pad_y;
  };

  template<typename T>
  T profile(const std::string & key, const T & def)
  {
    return declare_parameter<T>("models." + active_model_ + "." + key, def);
  }

  // ---------------------------------------------------------------- setup
  std::vector<std::string> load_class_list(const std::string & path)
  {
    std::vector<std::string> classes;
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
      RCLCPP_ERROR(get_logger(), "Cannot open classes file: %s", path.c_str());
      return classes;
    }
    std::string line;
    while (std::getline(ifs, line)) {
      if (!line.empty() && line.back() == '\r') line.pop_back();
      if (!line.empty()) classes.push_back(line);
    }
    return classes;
  }

  // Ultralytics embeds {0: 'person', 1: 'bicycle', ...} as custom ONNX metadata key "names"
  void load_names_from_metadata()
  {
    try {
      Ort::AllocatorWithDefaultOptions alloc;
      auto md = session_->GetModelMetadata();
      auto value = md.LookupCustomMetadataMapAllocated("names", alloc);
      if (!value) return;
      const std::string s = value.get();
      const std::regex re(R"re((\d+)\s*:\s*(?:'([^']*)'|"([^"]*)"))re");
      std::map<int, std::string> names;
      for (std::sregex_iterator it(s.begin(), s.end(), re), end; it != end; ++it) {
        names[std::stoi((*it)[1])] = (*it)[2].matched ? (*it)[2].str() : (*it)[3].str();
      }
      if (names.empty()) return;
      class_names_.assign(names.rbegin()->first + 1, "");
      for (const auto & [id, name] : names) class_names_[id] = name;
      RCLCPP_INFO(get_logger(), "Loaded %zu class names from ONNX metadata", class_names_.size());
    } catch (const std::exception & e) {
      RCLCPP_WARN(get_logger(), "Could not read class names from model metadata: %s", e.what());
    }
  }

  void append_tensorrt(Ort::SessionOptions & so)
  {
    std::string cache = trt_cache_path_;
    if (cache.empty()) {
      const char * home = std::getenv("HOME");
      cache = std::string(home ? home : "/tmp") + "/.cache/yolo26_ros2/" + active_model_;
    }
    std::filesystem::create_directories(cache);

    const OrtApi & api = Ort::GetApi();
    OrtTensorRTProviderOptionsV2 * trt = nullptr;
    Ort::ThrowOnError(api.CreateTensorRTProviderOptions(&trt));

    const std::string dev = std::to_string(device_id_);
    const std::vector<const char *> keys{
      "device_id", "trt_fp16_enable", "trt_engine_cache_enable", "trt_engine_cache_path"};
    const std::vector<const char *> vals{
      dev.c_str(), trt_fp16_ ? "1" : "0", "1", cache.c_str()};
    try {
      Ort::ThrowOnError(api.UpdateTensorRTProviderOptions(trt, keys.data(), vals.data(), keys.size()));
      Ort::ThrowOnError(api.SessionOptionsAppendExecutionProvider_TensorRT_V2(so, trt));
    } catch (...) {
      api.ReleaseTensorRTProviderOptions(trt);
      throw;
    }
    api.ReleaseTensorRTProviderOptions(trt);
    RCLCPP_INFO(get_logger(), "TensorRT provider: fp16=%d, engine cache=%s", trt_fp16_, cache.c_str());
  }

  std::unique_ptr<Ort::Session> make_session(const std::string & provider)
  {
    Ort::SessionOptions so;
    so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    if (num_threads_ > 0) so.SetIntraOpNumThreads(num_threads_);
    if (provider == "tensorrt") append_tensorrt(so);
    if (provider == "tensorrt" || provider == "cuda") {
      // For tensorrt this registers CUDA as the fallback for ops TensorRT can't take
      OrtCUDAProviderOptions cuda_opts{};
      cuda_opts.device_id = device_id_;
      so.AppendExecutionProvider_CUDA(cuda_opts);
    }
    return std::make_unique<Ort::Session>(env_, model_path_.c_str(), so);
  }

  void read_io_info()
  {
    Ort::AllocatorWithDefaultOptions alloc;
    input_name_ = session_->GetInputNameAllocated(0, alloc).get();
    output_name_ = session_->GetOutputNameAllocated(0, alloc).get();
    auto in_shape = session_->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    if (in_shape.size() == 4 && in_shape[2] > 0 && in_shape[3] > 0) {
      input_height_ = static_cast<int>(in_shape[2]);
      input_width_ = static_cast<int>(in_shape[3]);
    }
    blob_.assign(static_cast<size_t>(3) * input_width_ * input_height_, 0.f);
  }

  void init_session()
  {
    std::string providers;
    for (const auto & p : Ort::GetAvailableProviders()) providers += p + " ";
    RCLCPP_INFO(get_logger(), "ONNX Runtime available providers: %s", providers.c_str());

    std::vector<std::string> chain;
    if (provider_ == "tensorrt") chain = {"tensorrt", "cuda", "cpu"};
    else if (provider_ == "cuda") chain = {"cuda", "cpu"};
    else chain = {"cpu"};

    std::string last_error;
    for (const auto & p : chain) {
      try {
        if (p == "tensorrt") {
          RCLCPP_INFO(get_logger(),
                      "Initializing TensorRT. The first run builds the engine and can take several "
                      "minutes (it is cached afterwards)...");
        }
        session_ = make_session(p);
        read_io_info();
        warm_up();  // TensorRT engines are built here, surfaces provider failures early
        active_provider_ = p;
        break;
      } catch (const std::exception & e) {
        last_error = e.what();
        session_.reset();
        RCLCPP_WARN(get_logger(), "Provider '%s' failed: %s", p.c_str(), e.what());
      }
    }
    if (!session_) {
      throw std::runtime_error("Could not create an inference session. Last error: " + last_error);
    }

    // Class names: explicit file wins, then ONNX metadata, else "class_<id>"
    if (!classes_path_.empty()) class_names_ = load_class_list(classes_path_);
    if (class_names_.empty()) load_names_from_metadata();
    if (class_names_.empty()) {
      RCLCPP_WARN(get_logger(), "No class names available; using class_<id>");
    }
  }

  void warm_up()
  {
    cv::Mat dummy(input_height_, input_width_, CV_8UC3, cv::Scalar(114, 114, 114));
    detect(dummy);
  }

  // ------------------------------------------------------- preprocessing
  // Ultralytics-style letterbox: keep aspect ratio, centered, gray (114) padding
  cv::Mat letterbox(const cv::Mat & src, Letterbox & lb) const
  {
    const float r = std::min(input_width_ / static_cast<float>(src.cols),
                             input_height_ / static_cast<float>(src.rows));
    const int new_w = std::max(1, static_cast<int>(std::round(src.cols * r)));
    const int new_h = std::max(1, static_cast<int>(std::round(src.rows * r)));
    const int left = (input_width_ - new_w) / 2;
    const int top = (input_height_ - new_h) / 2;

    cv::Mat resized;
    cv::resize(src, resized, cv::Size(new_w, new_h), 0, 0, cv::INTER_LINEAR);
    cv::Mat out(input_height_, input_width_, CV_8UC3, cv::Scalar(114, 114, 114));
    resized.copyTo(out(cv::Rect(left, top, new_w, new_h)));

    lb = {r, static_cast<float>(left), static_cast<float>(top)};
    return out;
  }

  // BGR uint8 HWC -> RGB float32 CHW [0,1] written straight into blob_
  void fill_blob(const cv::Mat & padded)
  {
    cv::Mat rgb, f32;
    cv::cvtColor(padded, rgb, cv::COLOR_BGR2RGB);
    rgb.convertTo(f32, CV_32FC3, 1.0 / 255.0);
    const size_t hw = static_cast<size_t>(input_width_) * input_height_;
    std::vector<cv::Mat> planes{
      cv::Mat(input_height_, input_width_, CV_32F, blob_.data()),
      cv::Mat(input_height_, input_width_, CV_32F, blob_.data() + hw),
      cv::Mat(input_height_, input_width_, CV_32F, blob_.data() + 2 * hw)};
    cv::split(f32, planes);
  }

  // ------------------------------------------------------- postprocessing
  static bool make_box(float x1, float y1, float x2, float y2, const Letterbox & lb,
                       const cv::Size & img, cv::Rect & out)
  {
    x1 = std::clamp((x1 - lb.pad_x) / lb.scale, 0.f, static_cast<float>(img.width));
    x2 = std::clamp((x2 - lb.pad_x) / lb.scale, 0.f, static_cast<float>(img.width));
    y1 = std::clamp((y1 - lb.pad_y) / lb.scale, 0.f, static_cast<float>(img.height));
    y2 = std::clamp((y2 - lb.pad_y) / lb.scale, 0.f, static_cast<float>(img.height));
    out = cv::Rect(static_cast<int>(std::round(x1)), static_cast<int>(std::round(y1)),
                   static_cast<int>(std::round(x2 - x1)), static_cast<int>(std::round(y2 - y1)));
    return out.width > 0 && out.height > 0;
  }

  void decode_end2end(const float * data, int64_t n, const Letterbox & lb, const cv::Size & img,
                      std::vector<Detection> & out) const
  {
    for (int64_t i = 0; i < n; ++i) {
      const float * r = data + i * 6;
      if (r[4] < conf_threshold_) continue;
      cv::Rect box;
      if (!make_box(r[0], r[1], r[2], r[3], lb, img, box)) continue;
      out.push_back({static_cast<int>(std::lround(r[5])), r[4], box});
    }
  }

  void decode_raw(const float * data, int64_t d1, int64_t d2, const Letterbox & lb,
                  const cv::Size & img, std::vector<Detection> & out) const
  {
    const bool channels_first = d1 < d2;
    const int64_t attrs = channels_first ? d1 : d2;
    const int64_t anchors = channels_first ? d2 : d1;
    const int64_t nc = attrs - 4;
    auto at = [&](int64_t a, int64_t c) {
        return channels_first ? data[c * anchors + a] : data[a * attrs + c];
      };

    std::vector<int> class_ids;
    std::vector<float> confs;
    std::vector<cv::Rect> boxes, nms_boxes;
    constexpr int kClassOffset = 7680;  // class-aware NMS trick

    for (int64_t a = 0; a < anchors; ++a) {
      float best = 0.f;
      int best_c = -1;
      for (int64_t c = 0; c < nc; ++c) {
        const float s = at(a, 4 + c);
        if (s > best) { best = s; best_c = static_cast<int>(c); }
      }
      if (best_c < 0 || best < conf_threshold_) continue;

      const float cx = at(a, 0), cy = at(a, 1), w = at(a, 2), h = at(a, 3);
      cv::Rect box;
      if (!make_box(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, lb, img, box)) continue;
      class_ids.push_back(best_c);
      confs.push_back(best);
      boxes.push_back(box);
      nms_boxes.push_back(box + cv::Point(best_c * kClassOffset, best_c * kClassOffset));
    }

    std::vector<int> keep;
    cv::dnn::NMSBoxes(nms_boxes, confs, static_cast<float>(conf_threshold_),
                      static_cast<float>(nms_threshold_), keep);
    for (int i : keep) out.push_back({class_ids[i], confs[i], boxes[i]});
  }

  std::vector<Detection> detect(const cv::Mat & image)
  {
    std::vector<Detection> detections;

    Letterbox lb;
    cv::Mat padded = letterbox(image, lb);
    fill_blob(padded);

    Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::array<int64_t, 4> shape{1, 3, input_height_, input_width_};
    Ort::Value input = Ort::Value::CreateTensor<float>(
      mem, blob_.data(), blob_.size(), shape.data(), shape.size());

    const char * in_names[] = {input_name_.c_str()};
    const char * out_names[] = {output_name_.c_str()};
    auto outputs = session_->Run(Ort::RunOptions{nullptr}, in_names, &input, 1, out_names, 1);

    auto info = outputs[0].GetTensorTypeAndShapeInfo();
    const auto oshape = info.GetShape();
    if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || oshape.size() != 3) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000,
                            "Unsupported model output (need float32 [1,N,6] or [1,4+nc,A]). "
                            "Export with half=False.");
      return detections;
    }
    const float * data = outputs[0].GetTensorData<float>();

    if (oshape[2] == 6) {
      decode_end2end(data, oshape[1], lb, image.size(), detections);
    } else {
      decode_raw(data, oshape[1], oshape[2], lb, image.size(), detections);
    }
    return detections;
  }

  // ---------------------------------------------------------------- ROS
  std::string class_name(int id) const
  {
    return (id >= 0 && id < static_cast<int>(class_names_.size()) && !class_names_[id].empty()) ?
           class_names_[id] : "class_" + std::to_string(id);
  }

  void image_callback(const sensor_msgs::msg::Image::ConstSharedPtr msg)
  {
    cv_bridge::CvImagePtr cv_ptr;
    try {
      cv_ptr = cv_bridge::toCvCopy(msg, "bgr8");
    } catch (const cv_bridge::Exception & e) {
      RCLCPP_ERROR(get_logger(), "cv_bridge exception: %s", e.what());
      return;
    }
    cv::Mat & frame = cv_ptr->image;

    std::vector<Detection> detections;
    const auto t0 = std::chrono::steady_clock::now();
    try {
      detections = detect(frame);
    } catch (const Ort::Exception & e) {
      RCLCPP_ERROR(get_logger(), "ONNX Runtime error: %s", e.what());
      return;
    }
    const double ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - t0).count();
    RCLCPP_DEBUG(get_logger(), "%zu detections in %.1f ms", detections.size(), ms);

    vision_msgs::msg::Detection2DArray det_array;
    det_array.header = msg->header;
    for (const auto & d : detections) {
      vision_msgs::msg::Detection2D det;
      det.header = msg->header;

      vision_msgs::msg::ObjectHypothesisWithPose hyp;
      hyp.hypothesis.class_id = class_name(d.class_id);
      hyp.hypothesis.score = d.confidence;
      det.results.push_back(hyp);

      det.bbox.center.position.x = d.box.x + d.box.width / 2.0;
      det.bbox.center.position.y = d.box.y + d.box.height / 2.0;
      det.bbox.size_x = d.box.width;
      det.bbox.size_y = d.box.height;
      det_array.detections.push_back(det);
    }
    detections_pub_->publish(det_array);

    if (publish_annotated_ && annotated_pub_->get_subscription_count() > 0) {
      for (const auto & d : detections) {
        const cv::Scalar color((d.class_id * 67) % 256, (d.class_id * 131) % 256,
                               (d.class_id * 29 + 100) % 256);
        cv::rectangle(frame, d.box, color, 2);
        const std::string label = class_name(d.class_id) + " " + cv::format("%.2f", d.confidence);
        cv::putText(frame, label, cv::Point(d.box.x, std::max(d.box.y - 5, 12)),
                    cv::FONT_HERSHEY_SIMPLEX, 0.6, color, 2);
      }
      annotated_pub_->publish(*cv_ptr->toImageMsg());
    }
  }

  // Parameters
  std::string active_model_, model_path_, classes_path_, provider_, active_provider_, trt_cache_path_;
  int input_width_, input_height_, device_id_, num_threads_;
  double conf_threshold_, nms_threshold_;
  bool trt_fp16_, publish_annotated_;

  // ONNX Runtime
  Ort::Env env_;
  std::unique_ptr<Ort::Session> session_;
  std::string input_name_, output_name_;
  std::vector<float> blob_;

  std::vector<std::string> class_names_;

  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_sub_;
  rclcpp::Publisher<vision_msgs::msg::Detection2DArray>::SharedPtr detections_pub_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr annotated_pub_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  try {
    rclcpp::spin(std::make_shared<Yolo26Node>());
  } catch (const std::exception & e) {
    RCLCPP_FATAL(rclcpp::get_logger("yolo26_node"), "%s", e.what());
    rclcpp::shutdown();
    return 1;
  }
  rclcpp::shutdown();
  return 0;
}
