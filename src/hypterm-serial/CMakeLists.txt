add_hecbench_benchmark(
    NAME hypterm
    MODEL serial
    SOURCES main.cpp reference.cpp kernels.cpp
    CATEGORIES stencils
)
