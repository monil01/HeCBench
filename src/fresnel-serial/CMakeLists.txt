cmake_minimum_required(VERSION 3.10)
project(fresnel_serial LANGUAGES C CXX)
add_executable(main sine.cpp fresnel.cpp cosine.cpp xchebyshev.cpp main.cpp)
target_compile_features(main PRIVATE cxx_std_17)
