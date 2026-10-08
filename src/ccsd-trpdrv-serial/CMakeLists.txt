cmake_minimum_required(VERSION 3.10)
project(ccsd_trpdrv_serial LANGUAGES C CXX)
add_executable(main ccsd_tengy.cpp ccsd_trpdrv.cpp main.cpp)
target_compile_features(main PRIVATE cxx_std_17)
