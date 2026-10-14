// Diagnostic only: compile the actual OMP source with pragmas ignored and no
// OpenMP flags/runtime. All its atom iterations execute serially on the CPU.
#ifndef MCMD_SOURCE_EXECUTABLE
#define force_kernel source_force_kernel
#define calculateForceKernel source_calculateForceKernel
#endif
#include "../mcmd-omp/force_kernel.cpp"
