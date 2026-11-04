cmake_minimum_required(VERSION 3.10)
project(kmeans_serial LANGUAGES C CXX)
add_executable(main read_input.c rmse.c cluster.c kmeans.c getopt.c)
target_compile_features(main PRIVATE cxx_std_17)
