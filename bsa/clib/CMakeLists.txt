# CMakeLists.txt

cmake_minimum_required(VERSION 3.12)
project(shape_analysis)
# add CMAKE_PREFIX_PATH to find libigl in conda environment sbrain
list(PREPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/cmake)
# include libigl
include(libigl)
# enbale t earget igl::glfw
igl_include(glfw)

# find libigl
# find_package(LIBIGL REQUIRED QUIET)
include_directories(${LIBIGL_INCLUDE_DIRS})

# Add the executable target
add_executable(sphere main.cpp)

# Link with libigl
# target_link_libraries(sphere ${LIBIGL_LIBRARIES})A
target_link_libraries(sphere PUBLIC 
  igl::glfw)
