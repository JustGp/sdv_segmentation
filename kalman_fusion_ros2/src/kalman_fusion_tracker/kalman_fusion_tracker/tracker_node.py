#!/usr/bin/env python3
"""
Nodo ROS 2: tracker con filtro de Kalman sobre clusters LiDAR + clase de YOLO + IMU.

Entradas  (todos los topicos son parametros, ver config/tracker.yaml):
  clusters_topic     vision_msgs/Detection3DArray  clusters del LiDAR (bbox.center = centroide)
  mask_topic         sensor_msgs/Image (mono8)     segmentacion YOLO: 0=fondo, v>0 -> class_names[v-1]
  camera_info_topic  sensor_msgs/CameraInfo        intrinsecos (imagen rectificada)
  imu_topic          sensor_msgs/Imu               velocidad angular z -> compensa el giro del vehiculo
  odom_topic         nav_msgs/Odometry (opcional)  velocidad propia -> velocidad de suelo del objeto
Salidas:
  objects_topic      kalman_fusion_msgs/TrackedObjectArray
  markers_topic      visualization_msgs/MarkerArray (para RViz)
"""
import math
from collections import deque

import numpy as np
import rclpy
import tf2_ros
from geometry_msgs.msg import Point
from kalman_fusion_msgs.msg import TrackedObject, TrackedObjectArray
from nav_msgs.msg import Odometry
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, Imu
from vision_msgs.msg import Detection3DArray
from visualization_msgs.msg import Marker, MarkerArray

from .geometry import (box_sample_points, decode_label_image, integrate_yaw,
                       project_to_image, transform_to_matrix, vote_mask_class)
from .kalman import Detection, Tracker

PALETTE = [(1.0, 0.3, 0.3), (0.3, 0.8, 0.3), (0.3, 0.5, 1.0),
           (1.0, 0.8, 0.2), (0.8, 0.3, 0.9), (0.2, 0.9, 0.9)]
UNKNOWN_COLOR = (0.6, 0.6, 0.6)


def stamp_to_sec(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


class KalmanFusionTracker(Node):
    def __init__(self):
        super().__init__('kalman_fusion_tracker')

        d = self.declare_parameter
        # topicos
        d('clusters_topic', '/lidar/clusters')
        d('mask_topic', '/yolo/mask')
        d('camera_info_topic', '/camera/camera_info')
        d('imu_topic', '/imu/data')
        d('odom_topic', '')
        d('objects_topic', '/tracker/objects')
        d('markers_topic', '/tracker/markers')
        # frames
        d('base_frame', 'base_link')
        d('camera_frame', '')
        # kalman
        d('sigma_meas', 0.2)
        d('sigma_acc', 1.5)
        d('sigma_v0', 5.0)
        d('n_confirm', 3)
        d('max_misses', 5)
        d('gate_chi2', 9.21)
        d('class_mismatch_penalty', 4.0)
        d('predict_horizon', 1.0)
        d('predict_step', 0.1)
        d('max_gap', 1.5)
        # fusion
        d('use_camera', True)
        d('class_names', ['person', 'bicycle', 'car', 'motorcycle', 'bus', 'truck'])
        d('max_mask_age', 0.3)
        d('min_mask_votes', 2)
        # imu
        d('imu_yaw_sign', 1.0)
        d('imu_buffer_s', 3.0)
        d('marker_lifetime', 0.5)

        p = lambda n: self.get_parameter(n).value  # noqa: E731
        self.base_frame = p('base_frame')
        self.camera_frame = p('camera_frame')
        self.use_camera = p('use_camera')
        self.class_names = list(p('class_names'))
        self.max_mask_age = p('max_mask_age')
        self.min_mask_votes = p('min_mask_votes')
        self.imu_sign = p('imu_yaw_sign')
        self.imu_buffer_s = p('imu_buffer_s')
        self.horizon = p('predict_horizon')
        self.pred_step = p('predict_step')
        self.max_gap = p('max_gap')
        self.marker_lifetime = p('marker_lifetime')

        self.tracker = Tracker(
            sigma_meas=p('sigma_meas'), sigma_acc=p('sigma_acc'), sigma_v0=p('sigma_v0'),
            n_confirm=p('n_confirm'), max_misses=p('max_misses'),
            gate_chi2=p('gate_chi2'), class_mismatch_penalty=p('class_mismatch_penalty'))

        # estado
        self.t_prev = None
        self.imu_buf = deque()              # (t, wz)
        self.ego_vel = np.zeros(2)
        self.cam_info = None
        self.mask = None                    # (t, ndarray)

        # TF
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # suscripciones
        qos = qos_profile_sensor_data
        self.create_subscription(Detection3DArray, p('clusters_topic'), self.clusters_cb, qos)
        self.create_subscription(Imu, p('imu_topic'), self.imu_cb, qos)
        if self.use_camera:
            self.create_subscription(Image, p('mask_topic'), self.mask_cb, qos)
            self.create_subscription(CameraInfo, p('camera_info_topic'), self.cam_info_cb, qos)
        odom_topic = p('odom_topic')
        if odom_topic:
            self.create_subscription(Odometry, odom_topic, self.odom_cb, qos)
        else:
            self.get_logger().warn(
                'odom_topic vacio: sin velocidad propia. La velocidad publicada sera RELATIVA '
                '(objeto - vehiculo). Con odometria sera la velocidad respecto al suelo.')

        # publicadores
        self.pub_objects = self.create_publisher(TrackedObjectArray, p('objects_topic'), 10)
        self.pub_markers = self.create_publisher(MarkerArray, p('markers_topic'), 10)

        self.get_logger().info(
            f"Tracker listo | clusters: {p('clusters_topic')} | imu: {p('imu_topic')} | "
            f"mask: {p('mask_topic') if self.use_camera else 'DESACTIVADA'} | "
            f"salida: {p('objects_topic')} | frame: {self.base_frame}")

    # ------------------------------------------------------------------ callbacks sencillos
    def imu_cb(self, msg):
        t = stamp_to_sec(msg.header.stamp)
        self.imu_buf.append((t, self.imu_sign * msg.angular_velocity.z))
        while self.imu_buf and t - self.imu_buf[0][0] > self.imu_buffer_s:
            self.imu_buf.popleft()

    def odom_cb(self, msg):
        v = msg.twist.twist.linear                  # expresada en child_frame (base_link)
        self.ego_vel = np.array([v.x, v.y])

    def cam_info_cb(self, msg):
        self.cam_info = msg

    def mask_cb(self, msg):
        try:
            arr = decode_label_image(msg.data, msg.height, msg.width, msg.step,
                                     msg.encoding, msg.is_bigendian)
        except ValueError as e:
            self.get_logger().error(str(e), throttle_duration_sec=5.0)
            return
        self.mask = (stamp_to_sec(msg.header.stamp), arr)

    # ------------------------------------------------------------------ TF
    def _lookup(self, target, source, stamp=None):
        """4x4 con p_target = T @ p_source. Intenta con stamp y cae al ultimo TF disponible."""
        try:
            if stamp is not None:
                try:
                    tf = self.tf_buffer.lookup_transform(
                        target, source, Time.from_msg(stamp), timeout=Duration(seconds=0.05))
                    return transform_to_matrix(tf)
                except tf2_ros.TransformException:
                    pass
            tf = self.tf_buffer.lookup_transform(target, source, Time())
            return transform_to_matrix(tf)
        except tf2_ros.TransformException as e:
            self.get_logger().warn(f'TF {source}->{target} no disponible: {e}',
                                   throttle_duration_sec=2.0)
            return None

    # ------------------------------------------------------------------ fusion con YOLO
    def _camera_context(self, src_frame, t_cluster):
        if not self.use_camera:
            return None
        if self.cam_info is None or self.mask is None:
            self.get_logger().info('Esperando camera_info y mascara de YOLO...',
                                   throttle_duration_sec=5.0)
            return None
        t_mask, mask = self.mask
        if abs(t_cluster - t_mask) > self.max_mask_age:
            self.get_logger().warn(
                f'Mascara desfasada {abs(t_cluster - t_mask):.2f}s > max_mask_age; '
                'clusters sin clase', throttle_duration_sec=5.0)
            return None
        cam_frame = self.camera_frame or self.cam_info.header.frame_id
        T = self._lookup(cam_frame, src_frame)      # extrinseca LiDAR->camara: estatica
        if T is None:
            return None
        K = np.array(self.cam_info.k, dtype=float).reshape(3, 3)
        sx = mask.shape[1] / self.cam_info.width if self.cam_info.width else 1.0
        sy = mask.shape[0] / self.cam_info.height if self.cam_info.height else 1.0
        return T, K, mask, sx, sy

    def _classify(self, ctx, center, quat, size):
        T, K, mask, sx, sy = ctx
        pts = box_sample_points(center, quat, size)
        pts_h = np.hstack([pts, np.ones((len(pts), 1))])
        pts_cam = (T @ pts_h.T).T[:, :3]
        u, v, valid = project_to_image(pts_cam, K)
        return vote_mask_class(mask, u, v, valid, sx, sy, self.min_mask_votes)

    # ------------------------------------------------------------------ callback principal
    def clusters_cb(self, msg):
        t = stamp_to_sec(msg.header.stamp)

        first = self.t_prev is None
        if not first:
            dt = t - self.t_prev
            if dt < 0.0 or dt > self.max_gap:
                self.get_logger().warn(f'Salto temporal dt={dt:.2f}s: reiniciando tracker')
                self.tracker.reset()
                first = True
            elif dt < 1e-4:
                return                                   # mensaje duplicado
        if first:
            dt, dpsi = 0.0, 0.0
        else:
            if not self.imu_buf:
                self.get_logger().warn('Sin datos de IMU: no se compensa el giro',
                                       throttle_duration_sec=5.0)
            dpsi = integrate_yaw(list(self.imu_buf), self.t_prev, t)

        src = msg.header.frame_id
        T_base = self._lookup(self.base_frame, src, msg.header.stamp)
        if T_base is None:
            return
        ctx = self._camera_context(src, t)

        dets = []
        for det in msg.detections:
            c = det.bbox.center.position
            q = det.bbox.center.orientation
            s = det.bbox.size
            center = np.array([c.x, c.y, c.z])
            if not np.all(np.isfinite(center)):
                continue
            pb = T_base @ np.append(center, 1.0)
            cls = -1
            if ctx is not None:
                cls = self._classify(ctx, center, (q.x, q.y, q.z, q.w), (s.x, s.y, s.z))
            dets.append(Detection(float(pb[0]), float(pb[1]), float(pb[2]),
                                  (s.x, s.y, s.z), cls))

        tracks = self.tracker.step(dets, dt, dpsi, self.ego_vel)
        self.t_prev = t
        self._publish(msg.header.stamp, tracks)

    # ------------------------------------------------------------------ salidas
    def _class_name(self, idx):
        return self.class_names[idx] if 0 <= idx < len(self.class_names) else 'unknown'

    def _marker(self, stamp, ns, mid, mtype):
        m = Marker()
        m.header.stamp = stamp
        m.header.frame_id = self.base_frame
        m.ns, m.id, m.type, m.action = ns, mid, mtype, Marker.ADD
        m.lifetime = Duration(seconds=self.marker_lifetime).to_msg()
        m.pose.orientation.w = 1.0
        return m

    def _publish(self, stamp, tracks):
        out = TrackedObjectArray()
        out.header.stamp = stamp
        out.header.frame_id = self.base_frame
        markers = MarkerArray()

        for tr in tracks:
            x = tr.kf.x
            P = tr.kf.P
            fut = tr.kf.predict_future(self.horizon, self.pred_step)
            t_end, pos_end, cov_end = fut[-1]
            speed = math.hypot(x[2], x[3])

            o = TrackedObject()
            o.id = int(tr.id)
            o.class_name = self._class_name(tr.cls)
            o.class_confidence = float(tr.cls_confidence)
            o.position.x, o.position.y, o.position.z = float(x[0]), float(x[1]), float(tr.z)
            o.velocity.x, o.velocity.y = float(x[2]), float(x[3])
            o.speed = float(speed)
            o.size.x, o.size.y, o.size.z = (float(v) for v in tr.size)
            o.predicted_horizon = float(t_end)
            o.predicted_position.x, o.predicted_position.y = float(pos_end[0]), float(pos_end[1])
            o.predicted_position.z = float(tr.z)
            o.predicted_sigma_x = float(math.sqrt(max(cov_end[0, 0], 0.0)))
            o.predicted_sigma_y = float(math.sqrt(max(cov_end[1, 1], 0.0)))
            o.position_sigma_x = float(math.sqrt(max(P[0, 0], 0.0)))
            o.position_sigma_y = float(math.sqrt(max(P[1, 1], 0.0)))
            o.hits = int(tr.hits)
            o.missed_frames = int(tr.misses)
            out.objects.append(o)

            # ---- RViz
            r, g, b = PALETTE[tr.cls % len(PALETTE)] if tr.cls >= 0 else UNKNOWN_COLOR
            sx, sy, sz = tr.size
            sz = sz if sz > 0.05 else 0.5
            diam = max(sx, sy, 0.3)

            m = self._marker(stamp, 'body', tr.id * 4, Marker.CYLINDER)
            m.pose.position.x, m.pose.position.y = float(x[0]), float(x[1])
            m.pose.position.z = float(tr.z)
            m.scale.x = m.scale.y = float(diam)
            m.scale.z = float(sz)
            m.color.r, m.color.g, m.color.b = r, g, b
            m.color.a = 0.5 if tr.misses == 0 else 0.2
            markers.markers.append(m)

            m = self._marker(stamp, 'label', tr.id * 4 + 1, Marker.TEXT_VIEW_FACING)
            m.pose.position.x, m.pose.position.y = float(x[0]), float(x[1])
            m.pose.position.z = float(tr.z + sz / 2 + 0.5)
            m.scale.z = 0.5
            m.color.r = m.color.g = m.color.b = m.color.a = 1.0
            m.text = f'#{tr.id} {o.class_name} {speed:.1f} m/s'
            markers.markers.append(m)

            if speed > 0.2:
                m = self._marker(stamp, 'velocity', tr.id * 4 + 2, Marker.ARROW)
                m.points = [Point(x=float(x[0]), y=float(x[1]), z=float(tr.z)),
                            Point(x=float(x[0] + x[2]), y=float(x[1] + x[3]), z=float(tr.z))]
                m.scale.x, m.scale.y = 0.1, 0.25
                m.color.r, m.color.g, m.color.b, m.color.a = 1.0, 1.0, 0.0, 1.0
                markers.markers.append(m)

            m = self._marker(stamp, 'prediction', tr.id * 4 + 3, Marker.LINE_STRIP)
            m.points = [Point(x=float(x[0]), y=float(x[1]), z=float(tr.z))]
            m.points += [Point(x=float(p_[0]), y=float(p_[1]), z=float(tr.z)) for _, p_, _ in fut]
            m.scale.x = 0.05
            m.color.r, m.color.g, m.color.b, m.color.a = r, g, b, 1.0
            markers.markers.append(m)

        self.pub_objects.publish(out)
        self.pub_markers.publish(markers)


def main(args=None):
    rclpy.init(args=args)
    node = KalmanFusionTracker()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
