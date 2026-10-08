cmake_minimum_required(VERSION 3.10)
project(dct8x8_serial LANGUAGES C CXX)
add_executable(main DCT8x8_gold.cpp kernels.cpp main.cpp)
target_compile_features(main PRIVATE cxx_std_17)
