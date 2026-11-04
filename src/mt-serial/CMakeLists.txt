cmake_minimum_required(VERSION 3.10)
project(mt_serial LANGUAGES C CXX)
add_executable(main MT_gold.cpp genmtrand.cpp MT.cpp)
target_compile_features(main PRIVATE cxx_std_17)
