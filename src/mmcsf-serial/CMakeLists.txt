add_executable(mmcsf-serial main.cpp)
target_compile_features(mmcsf-serial PRIVATE cxx_std_17)
target_compile_options(mmcsf-serial PRIVATE -ffp-contract=off)
