add_executable(stsg-serial main.cpp Filter.cpp)
target_compile_features(stsg-serial PRIVATE cxx_std_17)
target_compile_options(stsg-serial PRIVATE -ffp-contract=off)
