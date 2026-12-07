from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    topic_arg = DeclareLaunchArgument("topic", default_value="/audio_context")
    cloud_arg = DeclareLaunchArgument("enable_cloud_transcription", default_value="false")

    return LaunchDescription([
        topic_arg,
        cloud_arg,
        Node(
            package="audio_cim",
            executable="audio_context_node",
            name="audio_context_node",
            parameters=[{
                "topic": LaunchConfiguration("topic"),
                "enable_cloud_transcription": LaunchConfiguration("enable_cloud_transcription"),
            }],
        ),
    ])
