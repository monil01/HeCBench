cmake_minimum_required(VERSION 3.10)
project(slit_serial LANGUAGES CXX)

add_executable(main main.cpp)
target_compile_features(main PRIVATE cxx_std_17)
target_link_libraries(main m)
