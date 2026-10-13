cmake_minimum_required(VERSION 3.10)
project(sc_serial LANGUAGES CXX)
add_executable(sc-serial main.cpp)
target_compile_features(sc-serial PRIVATE cxx_std_17)
