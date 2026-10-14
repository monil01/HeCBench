cmake_minimum_required(VERSION 3.16)
project(inversek2j_serial LANGUAGES CXX)
add_executable(inversek2j-serial main.cpp)
target_compile_features(inversek2j-serial PRIVATE cxx_std_17)
