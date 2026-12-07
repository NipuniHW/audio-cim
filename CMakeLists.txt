cmake_minimum_required(VERSION 3.8)
project(audio_cim)

find_package(ament_cmake REQUIRED)
find_package(rclpy REQUIRED)
find_package(std_msgs REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(rosidl_default_generators REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/AudioContext.msg"
  DEPENDENCIES std_msgs builtin_interfaces
)

install(DIRECTORY audio_cim
  DESTINATION lib/${PROJECT_NAME}
)

install(PROGRAMS
  nodes/audio_context_node
  nodes/audio_context_node.py
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY
  launch
  models
  DESTINATION share/${PROJECT_NAME}
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
