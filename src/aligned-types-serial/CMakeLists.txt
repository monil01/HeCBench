cmake_minimum_required(VERSION 3.16)
project(aligned_types_serial LANGUAGES CXX)
add_executable(aligned-types-serial main.cpp kernels.cpp)
target_compile_features(aligned-types-serial PRIVATE cxx_std_17)
target_compile_options(aligned-types-serial PRIVATE -O3 -Wall -Wextra -fno-lto
  -fno-tree-vectorize -fno-tree-slp-vectorize -fno-tree-loop-distribute-patterns)
target_link_options(aligned-types-serial PRIVATE -fno-lto)
set_property(TARGET aligned-types-serial PROPERTY INTERPROCEDURAL_OPTIMIZATION FALSE)
