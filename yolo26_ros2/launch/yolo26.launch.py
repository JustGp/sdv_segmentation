import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def launch_setup(context, *args, **kwargs):
    params = [LaunchConfiguration('params_file').perform(context)]

    # Optional override of `active_model` from the command line
    model = LaunchConfiguration('model').perform(context)
    if model:
        params.append({'active_model': model})

    return [Node(
        package='yolo26_ros2',
        executable='yolo26_node',
        name='yolo26_node',
        output='screen',
        parameters=params,
        remappings=[('image_raw', LaunchConfiguration('image_topic').perform(context))],
    )]


def generate_launch_description():
    default_cfg = os.path.join(
        get_package_share_directory('yolo26_ros2'), 'config', 'models.yaml')

    return LaunchDescription([
        DeclareLaunchArgument('params_file', default_value=default_cfg,
                              description='YAML with the model profiles'),
        DeclareLaunchArgument('model', default_value='',
                              description='Profile name; overrides active_model in the YAML'),
        DeclareLaunchArgument('image_topic', default_value='/camera/image_raw'),
        OpaqueFunction(function=launch_setup),
    ])
