import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    default_cfg = os.path.join(
        get_package_share_directory('kalman_fusion_tracker'), 'config', 'tracker.yaml')
    return LaunchDescription([
        DeclareLaunchArgument('config', default_value=default_cfg),
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        Node(
            package='kalman_fusion_tracker',
            executable='tracker_node',
            name='kalman_fusion_tracker',
            output='screen',
            parameters=[LaunchConfiguration('config'),
                        {'use_sim_time': LaunchConfiguration('use_sim_time')}],
        ),
    ])
