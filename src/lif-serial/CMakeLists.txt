cmake_minimum_required(VERSION 3.16)
project(lif_serial LANGUAGES CXX)
add_executable(lif-serial main.cpp kernels.cpp)
target_compile_features(lif-serial PRIVATE cxx_std_17)
target_compile_options(lif-serial PRIVATE -O3 -Wall -Wextra -fno-lto
  -fno-tree-vectorize -fno-tree-slp-vectorize)
target_link_options(lif-serial PRIVATE -fno-lto)
target_link_libraries(lif-serial PRIVATE m)
set_property(TARGET lif-serial PROPERTY INTERPROCEDURAL_OPTIMIZATION FALSE)
