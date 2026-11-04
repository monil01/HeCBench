cmake_minimum_required(VERSION 3.10)
project(sph_serial LANGUAGES C CXX)
add_executable(main fileio.cpp geometry.cpp fluid.cpp)
target_compile_features(main PRIVATE cxx_std_17)
