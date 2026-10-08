cmake_minimum_required(VERSION 3.10)
project(cfd_serial LANGUAGES C CXX)
add_executable(main euler3d.cpp)
target_compile_features(main PRIVATE cxx_std_17)
