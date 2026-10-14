cmake_minimum_required(VERSION 3.10)
project(bitpermute_serial LANGUAGES CXX)

add_executable(main main.cpp)
target_compile_features(main PRIVATE cxx_std_17)
add_executable(bitpermute-accuracy accuracy.cpp)
target_compile_features(bitpermute-accuracy PRIVATE cxx_std_17)
