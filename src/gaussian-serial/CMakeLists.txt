cmake_minimum_required(VERSION 3.10)
project(gaussian_serial LANGUAGES C CXX)
add_executable(main gaussianElim.cpp utils.cpp)
target_compile_features(main PRIVATE cxx_std_17)
