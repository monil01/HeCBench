cmake_minimum_required(VERSION 3.10)
project(backprop_serial LANGUAGES C CXX)
add_executable(main backprop.cpp facetrain.cpp imagenet.cpp main.cpp)
target_compile_features(main PRIVATE cxx_std_17)
