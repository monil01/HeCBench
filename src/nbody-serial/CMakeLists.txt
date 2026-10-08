cmake_minimum_required(VERSION 3.10)
project(nbody_serial LANGUAGES C CXX)
add_executable(main main.cpp GSimulation.cpp)
target_compile_features(main PRIVATE cxx_std_17)
