cmake_minimum_required(VERSION 3.10)
project(morphology_serial LANGUAGES C CXX)
add_executable(main morphology.cpp main.cpp)
target_compile_features(main PRIVATE cxx_std_17)
