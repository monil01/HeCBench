cmake_minimum_required(VERSION 3.10)
project(lanczos_serial LANGUAGES C CXX)
add_executable(main main.cpp lanczos.cpp)
target_compile_features(main PRIVATE cxx_std_17)
