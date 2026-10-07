cmake_minimum_required(VERSION 3.10)
project(minimap2_serial CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include_directories(include)
add_executable(main src/main.cpp src/host_data_io.cpp src/host_kernel.cpp)
