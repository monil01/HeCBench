cmake_minimum_required(VERSION 3.10)
project(hungarian_serial LANGUAGES CXX)
add_executable(main main.cpp solver.cpp)
target_compile_features(main PRIVATE cxx_std_17)
