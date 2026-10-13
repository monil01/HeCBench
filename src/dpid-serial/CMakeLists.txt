add_executable(dpid-serial main.cpp kernels.cpp initialize.cpp oracle.cpp)
target_compile_features(dpid-serial PRIVATE cxx_std_17)
target_compile_options(dpid-serial PRIVATE -ffp-contract=off)
