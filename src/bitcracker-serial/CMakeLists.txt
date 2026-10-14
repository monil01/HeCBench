cmake_minimum_required(VERSION 3.10)
project(bitcracker_serial LANGUAGES CXX)
add_executable(bitcracker-serial main.cpp)
target_compile_features(bitcracker-serial PRIVATE cxx_std_17)
