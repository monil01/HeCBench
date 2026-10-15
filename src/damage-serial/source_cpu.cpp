// Literal computational helper from damage-cuda/reference.h, MIT Tim Dodwell
// 2020. Only local includes; allocation/printf removed from original validate.
#include "damage.h"
void source_cpu(int m, int n, const int *nlist, const int *family,
                int *n_neigh_ref, double *damage_ref) {
  const int block_size = BLOCK_SIZE;
  for (int i = 0; i < m; i++) {
    int lb = i * block_size;
    int ub = lb + block_size;
    if (ub > n) ub = n;

    int sum = 0;
    for (int j = lb; j < ub; j++) {
      sum += nlist[j] != -1 ? 1 : 0;
    }

    int neighbours = sum;
    n_neigh_ref[i] = neighbours;
    damage_ref[i] = 1.0 - (double) neighbours / (double) (family[i]);
  }
}
