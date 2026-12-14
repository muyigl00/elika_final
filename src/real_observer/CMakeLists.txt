cmake_minimum_required(VERSION 3.16)
project(shahed_real_observer)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_compile_options(-Wall -Wextra -Wpedantic)

find_package(ament_cmake REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(diagnostic_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core dnn imgproc)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(shahed_real_interfaces REQUIRED)

add_library(observer_core src/observer_core.cpp)
target_include_directories(observer_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)

add_executable(observer_node src/observer_node.cpp)
target_link_libraries(observer_node observer_core)
ament_target_dependencies(observer_node
  diagnostic_msgs geometry_msgs nav_msgs rclcpp sensor_msgs shahed_real_interfaces)

add_executable(onnx_detector_node src/onnx_detector_node.cpp)
target_link_libraries(onnx_detector_node ${OpenCV_LIBRARIES})
target_include_directories(onnx_detector_node PRIVATE ${OpenCV_INCLUDE_DIRS})
ament_target_dependencies(onnx_detector_node cv_bridge rclcpp sensor_msgs shahed_real_interfaces)

if(BUILD_TESTING)
  find_package(ament_cmake_test REQUIRED)
  add_executable(test_observer_core tests/test_observer_core.cpp)
  target_link_libraries(test_observer_core observer_core)
  add_test(NAME observer_core COMMAND test_observer_core)
endif()

install(TARGETS observer_core observer_node onnx_detector_node
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY include/ DESTINATION include)
install(DIRECTORY launch DESTINATION share/${PROJECT_NAME})
ament_export_include_directories(include)
ament_export_libraries(observer_core)
ament_package()
