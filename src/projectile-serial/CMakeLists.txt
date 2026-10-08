cmake_minimum_required(VERSION 3.10)
project(projectile_serial LANGUAGES CXX)
add_executable(main main.cpp)
target_link_libraries(main m)
