cmake_minimum_required(VERSION 3.10)
project(merkle_serial LANGUAGES CXX)
add_executable(merkle-serial main.cpp)
target_compile_features(merkle-serial PRIVATE cxx_std_17)
