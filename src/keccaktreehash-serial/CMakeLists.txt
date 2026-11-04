cmake_minimum_required(VERSION 3.10)
project(keccaktreehash_serial LANGUAGES C CXX)
add_executable(main main.cpp Test.cpp KeccakF.cpp KeccakTreeCPU.cpp KeccakTreeGPU.cpp)
target_compile_features(main PRIVATE cxx_std_17)
