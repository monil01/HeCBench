// Scalar serialization of damage-omp/kernel.h (MIT, Tim Dodwell 2020).
#include "damage.h"
static uint64_t calls[2] = {};
uint64_t production_calls(int variant) { return calls[variant]; }

// Literal recurrence from both original drivers; unsigned wrap then mod 2^63.
double LCG_random_double(uint64_t * seed)
{
  const unsigned long m = 9223372036854775808ULL; // 2^63
  const unsigned long a = 2806196910506780709ULL;
  const unsigned long c = 1ULL;
  *seed = (a * (*seed) + c) % m;
  return (double) (*seed) / (double) m;
}

void initialize(int n, int *nlist, int *family, uint64_t *seed) {
  for (int i = 0; i < n; i++)
    nlist[i] = (LCG_random_double(seed) > 0.5) ? 1 : -1;
  const int m = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
  for (int i = 0; i < m; i++) {
    int s = 0;
    for (int j = 0; j < BLOCK_SIZE; j++) {
      // P1: reference/kernel-defined valid-neighbor domain, no padded draws.
      if (i*BLOCK_SIZE+j < n)
        s += (nlist[i*BLOCK_SIZE+j] != -1) ? 1 : 0;
    }
    family[i] = s + 1 + s * LCG_random_double(seed);
  }
}

void damage_of_node(int n, const int *nlist, const int *family,
                    int *n_neigh, double *damage) {
  ++calls[0];
  const int m = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
  for (int nid = 0; nid < m; ++nid) {
    int local_cache[BLOCK_SIZE];
    // Complete all lane loads before the first reduction stage (barrier).
    for (int local_id = 0; local_id < BLOCK_SIZE; ++local_id) {
      const int global_id = nid * BLOCK_SIZE + local_id;
      local_cache[local_id] = global_id < n ? (nlist[global_id] != -1 ? 1 : 0) : 0;
    }
    // Every iteration completes all active lanes before the next barrier.
    for (int i = BLOCK_SIZE/2; i > 0; i /= 2)
      for (int local_id = 0; local_id < i; ++local_id)
        local_cache[local_id] += local_cache[local_id + i];
    int neighbours = local_cache[0];
    n_neigh[nid] = neighbours;
    damage[nid] = 1.0 - (double) neighbours / (double) (family[nid]);
  }
}

void damage_of_node_optimized(int m, int n, const int *nlist, const int *family,
                              int *n_neigh, double *damage) {
  ++calls[1];
  // OMP's explicit bounded per-block integer reduction, not the tree kernel.
  // At most 256 terms: all legal integer reduction orders are exact here.
  for (int nid = 0; nid < m; nid++) {
    int lb = nid * BLOCK_SIZE;
    int ub = (lb + BLOCK_SIZE < n) ? lb + BLOCK_SIZE : n;
    int sum = 0;
    for (int i = lb; i < ub; i++)
      sum += nlist[i] != -1 ? 1 : 0;
    n_neigh[nid] = sum;
    damage[nid] = 1.0 - (double) sum / (double) (family[nid]);
  }
}
