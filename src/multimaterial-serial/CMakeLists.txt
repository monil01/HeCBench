cmake_minimum_required(VERSION 3.10)
project(multimaterial_serial LANGUAGES C CXX)
add_executable(main compact.cpp full_matrix.cpp multimat.cpp)
target_compile_features(main PRIVATE cxx_std_17)
