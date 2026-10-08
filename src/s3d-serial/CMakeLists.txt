cmake_minimum_required(VERSION 3.10)
project(s3d_serial LANGUAGES C CXX)
add_executable(main S3D.cpp main.cpp OptionParser.cpp Option.cpp)
target_compile_features(main PRIVATE cxx_std_17)
