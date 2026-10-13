add_executable(marchingCubes-serial main.cpp)
target_compile_features(marchingCubes-serial PRIVATE cxx_std_17)
target_compile_options(marchingCubes-serial PRIVATE -ffp-contract=off)
