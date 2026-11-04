cmake_minimum_required(VERSION 3.10)
project(linearprobing_serial LANGUAGES C CXX)
add_executable(main test.cpp main.cpp linearprobing.cpp)
target_compile_features(main PRIVATE cxx_std_17)
