# The repository registration helper does not support serial and automatically
# links MPI for sparkler. Keep this host-only target independent of that helper.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    cmake_minimum_required(VERSION 3.16)
    project(sparkler_serial LANGUAGES CXX)
endif()
add_executable(sparkler-serial main.cpp)
target_compile_features(sparkler-serial PRIVATE cxx_std_17)
