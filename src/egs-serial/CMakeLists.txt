add_executable(egs-serial main.cpp)
target_compile_features(egs-serial PRIVATE cxx_std_17)
target_compile_options(egs-serial PRIVATE -ffp-contract=off)
