cmake_minimum_required(VERSION 3.10)
project(fdtd3d_serial LANGUAGES C CXX)
add_executable(main FDTD3dGPU.cpp cmd_arg_reader.cpp shrUtils.cpp FDTD3dReference.cpp main.cpp)
target_compile_features(main PRIVATE cxx_std_17)
