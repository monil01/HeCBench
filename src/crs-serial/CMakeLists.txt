cmake_minimum_required(VERSION 3.10)
project(crs_serial LANGUAGES C CXX)
add_executable(main utils.cpp galois.cpp jerasure.cpp GCRSMatrix.cpp main.cpp)
target_compile_features(main PRIVATE cxx_std_17)
