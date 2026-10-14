cmake_minimum_required(VERSION 3.10)
project(ans_serial LANGUAGES CXX)
add_library(ans-codec STATIC src/ans_encoder.cc src/ans_table_generator.cc
  src/multians_codetable.cc src/multians_gpu_decoder.cc
  src/multians_input_buffer.cc src/multians_output_buffer.cc src/multians_util.cc)
target_include_directories(ans-codec PUBLIC include)
target_compile_features(ans-codec PUBLIC cxx_std_17)
add_executable(ans-serial src/main.cc)
target_link_libraries(ans-serial PRIVATE ans-codec)
add_executable(ans-accuracy accuracy.cpp)
target_link_libraries(ans-accuracy PRIVATE ans-codec)
enable_testing()
add_test(NAME ans-mathematical-codec COMMAND ans-accuracy)
