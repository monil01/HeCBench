cmake_minimum_required(VERSION 3.10)
project(dslash_serial LANGUAGES C CXX)
add_executable(main kernels.cpp main.cpp dslash.cpp)
target_compile_features(main PRIVATE cxx_std_17)
