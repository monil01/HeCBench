cmake_minimum_required(VERSION 3.10)
project(qtclustering_serial LANGUAGES C CXX)
add_executable(main comm.cpp main.cpp QTC.cpp Option.cpp OptionParser.cpp libdata.cpp)
target_compile_features(main PRIVATE cxx_std_17)
