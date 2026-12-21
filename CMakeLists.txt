cmake_minimum_required(VERSION 3.10)
project(robocup_grasp LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(octomap REQUIRED)

# Standalone regression for machines without ROS. Same occupancy.hpp as the mapper.
option(OCTOMAP_ONLY "Build only the standalone occupancy test" OFF)
if(NOT OCTOMAP_ONLY)
  find_package(catkin REQUIRED COMPONENTS
    roscpp geometry_msgs sensor_msgs std_msgs moveit_msgs moveit_core
    moveit_ros_planning octomap_msgs geometric_shapes message_generation)
  catkin_python_setup()
  add_service_files(FILES UpdateMap.srv PlanStage.srv)
  generate_messages(DEPENDENCIES sensor_msgs geometry_msgs moveit_msgs std_msgs)
  catkin_package(CATKIN_DEPENDS message_runtime sensor_msgs geometry_msgs std_msgs moveit_msgs)
  foreach(node scene_octomap plan_stage)
    add_executable(${node} src/${node}.cpp)
    add_dependencies(${node} ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
    target_include_directories(${node} PRIVATE ${catkin_INCLUDE_DIRS} ${OCTOMAP_INCLUDE_DIRS})
    target_link_libraries(${node} ${catkin_LIBRARIES} ${OCTOMAP_LIBRARIES})
  endforeach()
  catkin_install_python(PROGRAMS scripts/arm_task.py scripts/detect_image.py scripts/probe_moveit.py
    scripts/calibrate_handeye.py scripts/graspnet_probe.py scripts/capture_rgbd.py
    DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})
  install(TARGETS scene_octomap plan_stage RUNTIME DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})
  install(DIRECTORY config launch DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
          PATTERN "*.local.yaml" EXCLUDE)
endif()
if(OCTOMAP_ONLY OR CATKIN_ENABLE_TESTING)
  enable_testing()
  add_executable(octomap_probe tests/octomap_probe.cpp)
  target_include_directories(octomap_probe PRIVATE src ${OCTOMAP_INCLUDE_DIRS})
  target_link_libraries(octomap_probe ${OCTOMAP_LIBRARIES})
  add_test(NAME occupancy COMMAND octomap_probe)
endif()

