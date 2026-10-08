cmake_minimum_required(VERSION 3.10)
project(compute_score_serial LANGUAGES C CXX)
add_executable(main options.cpp main.cpp)
target_compile_features(main PRIVATE cxx_std_17)
