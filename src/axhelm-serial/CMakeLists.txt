cmake_minimum_required(VERSION 3.18)
project(axhelm_serial LANGUAGES C CXX)
add_executable(main meshBasis.cpp main.cpp)
target_compile_features(main PRIVATE cxx_std_17)
target_compile_definitions(main PRIVATE dfloat=float dlong=int)
target_include_directories(main PRIVATE ../axhelm-cuda)
# Require installed sequential reference archives, not shared OpenBLAS defaults.
find_library(AXHELM_LAPACK NAMES liblapack.a
  PATHS /usr/lib/${CMAKE_LIBRARY_ARCHITECTURE}/lapack NO_DEFAULT_PATH REQUIRED)
find_library(AXHELM_BLAS NAMES libblas.a
  PATHS /usr/lib/${CMAKE_LIBRARY_ARCHITECTURE}/blas NO_DEFAULT_PATH REQUIRED)
target_link_libraries(main PRIVATE ${AXHELM_LAPACK} ${AXHELM_BLAS} gfortran)
