cmake_minimum_required(VERSION 3.19)
project(transcribir_vulkan LANGUAGES C CXX)

add_subdirectory(../whisper.cpp whisper.cpp)
add_executable(transcribir-vulkan main.cpp)
target_link_libraries(transcribir-vulkan PRIVATE whisper)
