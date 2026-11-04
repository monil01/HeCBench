cmake_minimum_required(VERSION 3.10)
project(simplemoc_serial LANGUAGES C CXX)
add_executable(main io.cpp init.cpp main.cpp)
target_compile_features(main PRIVATE cxx_std_17)
