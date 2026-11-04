cmake_minimum_required(VERSION 3.10)
project(hmm_serial LANGUAGES C CXX)
add_executable(main ViterbiCPU.cpp HiddenMarkovModel.cpp ViterbiGPU.cpp)
target_compile_features(main PRIVATE cxx_std_17)
