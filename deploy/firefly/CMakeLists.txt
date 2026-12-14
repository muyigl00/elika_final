cmake_minimum_required(VERSION 3.16)
project(elika_firefly_inference LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCV REQUIRED COMPONENTS core imgcodecs imgproc)

set(RKNN_SDK_ROOT "" CACHE PATH "Path to rknn-toolkit2 or rknpu2")
find_path(RKNN_INCLUDE_DIR rknn_api.h
  HINTS
    "${RKNN_SDK_ROOT}/rknpu2/runtime/Linux/librknn_api/include"
    "${RKNN_SDK_ROOT}/runtime/Linux/librknn_api/include"
    /usr/include /usr/local/include)
find_library(RKNN_LIBRARY NAMES rknnrt
  HINTS
    "${RKNN_SDK_ROOT}/rknpu2/runtime/Linux/librknn_api/aarch64"
    "${RKNN_SDK_ROOT}/runtime/Linux/librknn_api/aarch64"
    /usr/lib /usr/lib/aarch64-linux-gnu /usr/local/lib)

if(NOT RKNN_INCLUDE_DIR OR NOT RKNN_LIBRARY)
  message(FATAL_ERROR
    "RKNN Runtime C API not found. Set -DRKNN_SDK_ROOT=/path/to/rknn-toolkit2")
endif()

add_executable(elika_rknn_benchmark src/rknn_yolo26_benchmark.cpp)
target_include_directories(elika_rknn_benchmark PRIVATE "${RKNN_INCLUDE_DIR}")
target_link_libraries(elika_rknn_benchmark PRIVATE ${OpenCV_LIBS} "${RKNN_LIBRARY}")
target_compile_options(elika_rknn_benchmark PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(elika_rknn_benchmark PROPERTIES
  BUILD_RPATH "$ORIGIN"
  INSTALL_RPATH "$ORIGIN")

install(TARGETS elika_rknn_benchmark RUNTIME DESTINATION bin)
