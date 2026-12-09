# kalman_fusion_tracker

Tracker con filtro de Kalman: clusters LiDAR (Detection3DArray) + mascara YOLO (Image mono8) + IMU.

## Compilar
    cd ~/ros2_ws/src && cp -r <este zip descomprimido>/* .
    cd ~/ros2_ws && rosdep install --from-paths src -y --ignore-src
    colcon build --packages-up-to kalman_fusion_tracker && source install/setup.bash

## Ejecutar
    ros2 launch kalman_fusion_tracker tracker.launch.py
    # o cambiando topicos por linea de comandos:
    ros2 run kalman_fusion_tracker tracker_node --ros-args \
      -p clusters_topic:=/mi/clusters -p imu_topic:=/mi/imu -p objects_topic:=/mi/salida

## Velocidad publicada
- Con odom_topic: velocidad del objeto respecto al SUELO (ejes del vehiculo).
- Sin odom_topic: velocidad RELATIVA objeto-vehiculo (sube sigma_acc si el vehiculo gira).

## Pruebas del nucleo (sin ROS)
    python3 test/test_core.py
