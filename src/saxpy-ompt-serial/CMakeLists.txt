cmake_minimum_required(VERSION 3.16)
project(saxpy-ompt_serial LANGUAGES C)
add_executable(saxpy-ompt-serial main.c)
target_link_libraries(saxpy-ompt-serial PRIVATE m)
