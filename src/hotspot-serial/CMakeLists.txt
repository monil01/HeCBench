cmake_minimum_required(VERSION 3.16)
project(hotspot_serial LANGUAGES CXX)
add_executable(hotspot-serial hotspot.cpp)
target_compile_features(hotspot-serial PRIVATE cxx_std_17)
