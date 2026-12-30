cmake_minimum_required(VERSION 3.16)
project(GestureLighting LANGUAGES CXX)

# Use the same language standard on the Mac and Raspberry Pi.
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(gesture_lighting src/main.cpp)
