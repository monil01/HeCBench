cmake_minimum_required(VERSION 3.10)
project(aobench_serial LANGUAGES C CXX)
add_executable(main ao.cpp)
target_compile_features(main PRIVATE cxx_std_17)
