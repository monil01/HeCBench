add_executable(ced-serial main.cpp)
target_compile_features(ced-serial PRIVATE cxx_std_17)
target_compile_options(ced-serial PRIVATE -ffp-contract=off)
