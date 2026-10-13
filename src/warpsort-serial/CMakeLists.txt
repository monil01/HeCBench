cmake_minimum_required(VERSION 3.10)
project(warpsort_serial LANGUAGES CXX)
add_executable(main main.cpp warpsort.cpp)
target_compile_features(main PRIVATE cxx_std_17)
