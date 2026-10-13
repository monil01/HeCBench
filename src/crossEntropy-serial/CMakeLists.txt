add_executable(crossEntropy-serial main.cpp initialize.cpp backward.cpp oracle.cpp half.cpp)
target_compile_features(crossEntropy-serial PRIVATE cxx_std_17)
target_compile_options(crossEntropy-serial PRIVATE -ffp-contract=off)
