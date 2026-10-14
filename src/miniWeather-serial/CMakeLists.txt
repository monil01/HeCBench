cmake_minimum_required(VERSION 3.10)
project(miniWeather_serial LANGUAGES C CXX)
add_executable(main main.cpp)
target_compile_features(main PRIVATE cxx_std_17)
# main.cpp defaults are the original NX400/NZ200/time600/thermal standard.
add_executable(miniWeather-accuracy accuracy.cpp)
target_compile_features(miniWeather-accuracy PRIVATE cxx_std_17)
enable_testing()
add_test(NAME miniWeather-math COMMAND miniWeather-accuracy)
