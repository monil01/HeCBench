cmake_minimum_required(VERSION 3.16)
project(geodesic_serial LANGUAGES CXX)

add_executable(geodesic-serial main.cpp)
target_compile_features(geodesic-serial PRIVATE cxx_std_17)
