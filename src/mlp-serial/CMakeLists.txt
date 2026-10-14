cmake_minimum_required(VERSION 3.16)
project(mlp_serial LANGUAGES CXX)
add_executable(mlp-serial main.cpp)
target_compile_features(mlp-serial PRIVATE cxx_std_17)
