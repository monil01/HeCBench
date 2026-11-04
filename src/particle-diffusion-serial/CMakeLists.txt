cmake_minimum_required(VERSION 3.10)
project(particle_diffusion_serial LANGUAGES C CXX)
add_executable(main motionsim.cpp)
target_compile_features(main PRIVATE cxx_std_17)
