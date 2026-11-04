cmake_minimum_required(VERSION 3.10)
project(lulesh_serial LANGUAGES C CXX)
add_executable(main lulesh.cc lulesh-viz.cc lulesh-init.cc lulesh-util.cc)
target_compile_features(main PRIVATE cxx_std_17)
