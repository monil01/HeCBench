cmake_minimum_required(VERSION 3.16)
project(gemv_serial LANGUAGES CXX)
add_executable(gemv_serial main.cpp)
target_compile_features(gemv_serial PRIVATE cxx_std_17)
