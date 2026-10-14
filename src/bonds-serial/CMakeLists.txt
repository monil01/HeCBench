cmake_minimum_required(VERSION 3.10)
project(bonds_serial LANGUAGES C CXX)
add_executable(main bondsEngine.cpp)
target_compile_features(main PRIVATE cxx_std_17)
