add_executable(cc-serial main.cpp cc.cpp graph.cpp verify.cpp)
target_compile_features(cc-serial PRIVATE cxx_std_17)
