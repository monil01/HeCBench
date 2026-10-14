cmake_minimum_required(VERSION 3.10)
project(sw4ck_serial LANGUAGES C CXX)
add_executable(main main.cpp curvilinear4sg.cpp)
target_compile_features(main PRIVATE cxx_std_17)
