cmake_minimum_required(VERSION 3.10)
project(pad_serial LANGUAGES CXX)
add_executable(pad-serial main.cpp)
target_compile_features(pad-serial PRIVATE cxx_std_17)
