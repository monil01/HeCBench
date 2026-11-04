cmake_minimum_required(VERSION 3.10)
project(clenergy_serial LANGUAGES C CXX)
add_executable(main WKFUtils.cpp clenergy.cpp)
target_compile_features(main PRIVATE cxx_std_17)
