cmake_minimum_required(VERSION 3.10)
project(easyWave_serial LANGUAGES C CXX)
add_executable(main cOkadaEarthquake.cpp utilits.cpp cSphere.cpp cOkadaFault.cpp cOgrd.cpp main.cpp okada.cpp)
target_compile_features(main PRIVATE cxx_std_17)
