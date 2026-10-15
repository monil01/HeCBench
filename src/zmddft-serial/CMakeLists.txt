cmake_minimum_required(VERSION 3.10)
project(zmddft_serial LANGUAGES C CXX)
add_executable(main main.cpp)
target_compile_features(main PRIVATE cxx_std_17)
target_compile_options(main PRIVATE -Wall -Wextra -fno-tree-vectorize -fno-tree-slp-vectorize -ffp-contract=off)
option(ZMDDFT_BUILD_TESTS "Build original-source and independent accuracy fixtures" OFF)
if(ZMDDFT_BUILD_TESTS)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/source_cuda.h
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/emit_source.py
      ${CMAKE_CURRENT_BINARY_DIR}/source_cuda.h ${CMAKE_CURRENT_BINARY_DIR}/source-audit.json
    DEPENDS emit_source.py main.cpp ../zmddft-cuda/main.cu ../zmddft-omp/main.cpp)
  add_executable(accuracy verify.cpp ${CMAKE_CURRENT_BINARY_DIR}/source_cuda.h)
  target_include_directories(accuracy PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
  target_compile_features(accuracy PRIVATE cxx_std_17)
  target_compile_options(accuracy PRIVATE -Wall -Wextra -fno-tree-vectorize -fno-tree-slp-vectorize -ffp-contract=off)
endif()
