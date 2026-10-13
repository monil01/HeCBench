add_executable(lut-gemm-serial main.cpp initialize.cpp kernels.cpp oracle.cpp half.cpp)
target_compile_features(lut-gemm-serial PRIVATE cxx_std_17)
target_compile_options(lut-gemm-serial PRIVATE -ffp-contract=off)
