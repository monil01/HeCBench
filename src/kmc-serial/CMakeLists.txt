add_executable(kmc-serial main.cpp svm.cpp)
target_compile_features(kmc-serial PRIVATE cxx_std_17)
target_compile_options(kmc-serial PRIVATE -ffp-contract=off)
