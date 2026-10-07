cmake_minimum_required(VERSION 3.10)
project(wordcount_serial CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(main ../wordcount-sycl/main.cpp wc.cpp)
