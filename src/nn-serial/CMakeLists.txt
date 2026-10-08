cmake_minimum_required(VERSION 3.10)
project(nn_serial LANGUAGES C CXX)
add_executable(main nearestNeighbor.cpp utils.cpp)
target_compile_features(main PRIVATE cxx_std_17)
