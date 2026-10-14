cmake_minimum_required(VERSION 3.16)
project(hadamard_serial LANGUAGES CXX)
add_executable(hadamard-serial main.cpp)
target_compile_features(hadamard-serial PRIVATE cxx_std_17)
