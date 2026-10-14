add_executable(dwconv1d-serial main.cpp)
target_compile_features(dwconv1d-serial PRIVATE cxx_std_17)
target_compile_options(dwconv1d-serial PRIVATE -ffp-contract=off)
