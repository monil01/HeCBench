cmake_minimum_required(VERSION 3.10)
project(amgmk_serial LANGUAGES C CXX)
add_executable(main laplace.cpp csr_matrix.cpp main.cpp vector.cpp csr_matvec.cpp hypre_memory.cpp hypre_error.cpp)
target_compile_features(main PRIVATE cxx_std_17)
