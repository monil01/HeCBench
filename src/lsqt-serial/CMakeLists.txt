cmake_minimum_required(VERSION 3.10)
project(lsqt_serial LANGUAGES C CXX)
add_executable(main model_lattice.cpp charge.cpp lsqt.cpp main.cpp model_general.cpp sigma.cpp model.cpp vector.cpp anderson.cpp hamiltonian.cpp)
target_compile_features(main PRIVATE cxx_std_17)
