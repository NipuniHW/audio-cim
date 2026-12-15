from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    topic_arg = DeclareLaunchArgument("topic", default_value="/audio_context")
    cloud_arg = DeclareLaunchArgument("enable_cloud_transcription", default_value="true")
    delay_arg = DeclareLaunchArgument("loop_delay", default_value="0.0")

    return LaunchDescription([
        topic_arg,
        cloud_arg,
        delay_arg,
        Node(
            package="audio_cim",
            executable="audio_context_node",
            name="audio_context_node",
            output="screen",
            parameters=[{
                "topic": LaunchConfiguration("topic"),
                "enable_cloud_transcription": ParameterValue(
                    LaunchConfiguration("enable_cloud_transcription"), value_type=bool
                ),
                "loop_delay": ParameterValue(LaunchConfiguration("loop_delay"), value_type=float),
            }],
        ),
    ])
