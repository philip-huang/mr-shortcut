cmake_minimum_required(VERSION 3.14)
project(mr_shortcut_check)
set(CMAKE_CXX_STANDARD 14)

find_package(Boost REQUIRED system filesystem thread serialization)
find_package(catkin REQUIRED COMPONENTS
  roscpp moveit_core moveit_ros_planning moveit_ros_planning_interface moveit_visual_tools actionlib)
catkin_package()

# The upstream package does not export its library or headers, so both are named explicitly.
get_filename_component(MRS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../mr-shortcut/mr-shortcut" ABSOLUTE)
find_library(MRS_LIB mr-shortcut PATHS "${CATKIN_DEVEL_PREFIX}/lib" "${CATKIN_DEVEL_PREFIX}/../mr-shortcut/lib" NO_DEFAULT_PATH)
if(NOT MRS_LIB)
  message(FATAL_ERROR "libmr-shortcut.so not found: build the mr-shortcut package first")
endif()

add_executable(check_shortcuts src/check_shortcuts.cpp)
target_include_directories(check_shortcuts SYSTEM PRIVATE "${MRS_DIR}/include" ${catkin_INCLUDE_DIRS})
target_link_libraries(check_shortcuts ${MRS_LIB} ${catkin_LIBRARIES} ${Boost_LIBRARIES})
