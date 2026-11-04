cmake_minimum_required(VERSION 3.10)
project(rsbench_serial LANGUAGES C CXX)
add_executable(main utils.c main.c material.c io.c init.c simulation.c)
target_compile_features(main PRIVATE cxx_std_17)
