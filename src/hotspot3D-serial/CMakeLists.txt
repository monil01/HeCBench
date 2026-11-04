cmake_minimum_required(VERSION 3.10)
project(hotspot3D_serial LANGUAGES C CXX)
add_executable(main 3D.cpp 3D_helper.cpp)
target_compile_features(main PRIVATE cxx_std_17)
