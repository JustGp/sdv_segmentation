cmake_minimum_required(VERSION 3.8)
project(yolo26_ros2)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(vision_msgs REQUIRED)
find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc dnn)
find_package(cv_bridge REQUIRED)
find_package(onnxruntime_vendor REQUIRED)

add_executable(yolo26_node src/yolo26_node.cpp)
ament_target_dependencies(yolo26_node rclcpp sensor_msgs vision_msgs cv_bridge)
target_link_libraries(yolo26_node onnxruntime::onnxruntime ${OpenCV_LIBS})

install(TARGETS yolo26_node DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME})

ament_package()
