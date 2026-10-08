cmake_minimum_required(VERSION 3.10)
project(grep_serial LANGUAGES C CXX)
add_executable(main pnfa.cpp main.cpp putil.cpp regex.cpp nfautil.cpp)
target_compile_features(main PRIVATE cxx_std_17)
