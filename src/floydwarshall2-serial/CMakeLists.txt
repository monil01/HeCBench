cmake_minimum_required(VERSION 3.10)
project(floydwarshall2_serial LANGUAGES CXX)
add_executable(main main.cpp apsp.cpp)
target_compile_features(main PRIVATE cxx_std_17)
