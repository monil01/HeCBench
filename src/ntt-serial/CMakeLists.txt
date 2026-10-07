add_hecbench_benchmark(
    NAME ntt
    MODEL serial
    SOURCES main.cpp
    CATEGORIES algorithms
    INCLUDE_DIRS "${CMAKE_CURRENT_LIST_DIR}/../ntt-cuda"
)
