cmake_minimum_required(VERSION 3.10)
project(hypterm_serial LANGUAGES CXX)
add_executable(main main.cpp reference.cpp kernels.cpp offload.cpp state_io.cpp)
target_compile_features(main PRIVATE cxx_std_17)
