// Test only: compile the pristine original OMP body as a plain scalar CPU
// reference. No -fopenmp: pragmas are ignored and no runtime/thread is linked.
// Local host type/constants avoid the original header's SYCL fallback.
#include "distance.h"
#define distance_device pristine_source_distance
#include "../haversine-omp/distance.cpp"
#undef distance_device
