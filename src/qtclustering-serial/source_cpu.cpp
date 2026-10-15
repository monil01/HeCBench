// Validation-only host adaptation of the READ-ONLY original OMP candidate.
// One logical lane traverses sorted neighbors; its barriers are vacuous.
// The production implementation separately preserves all 64 source lanes.
#include <cmath>
#include <cstdlib>
#include <cstddef>
#define omp_get_thread_num() 0
#define omp_get_num_threads() 1
#define generate_candidate_cluster_compact_storage source_candidate
#include "../qtclustering-omp/kernels_compact_storage.h"
#undef generate_candidate_cluster_compact_storage
#undef omp_get_thread_num
#undef omp_get_num_threads

// Preserve the original RNG and float generation/distance expressions literally.
#define generate_synthetic_data source_generate
#include "../qtclustering-omp/libdata.cpp"
#undef generate_synthetic_data
