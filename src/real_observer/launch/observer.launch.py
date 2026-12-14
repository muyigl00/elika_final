from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    config = LaunchConfiguration("config")
    model = LaunchConfiguration("model")
    backend = LaunchConfiguration("backend")
    return LaunchDescription([
        DeclareLaunchArgument("config"),
        DeclareLaunchArgument("model"),
        DeclareLaunchArgument("backend", default_value="opencv_cpu"),
        Node(
            package="shahed_real_observer",
            executable="onnx_detector_node",
            name="shahed_onnx_detector",
            output="screen",
            parameters=[config, {"model_path": model, "backend": backend}],
        ),
        Node(
            package="shahed_real_observer",
            executable="observer_node",
            name="shahed_real_observer",
            output="screen",
            parameters=[config],
        ),
    ])
