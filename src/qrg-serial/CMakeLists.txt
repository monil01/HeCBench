cmake_minimum_required(VERSION 3.10)
project(qrg_serial LANGUAGES C CXX)
add_executable(main main.cpp reference.cpp)
target_compile_features(main PRIVATE cxx_std_17)
