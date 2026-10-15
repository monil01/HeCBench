#ifndef DAMAGE_SERIAL_H
#define DAMAGE_SERIAL_H
#include <cstdint>
enum { BLOCK_SIZE = 256 };
double LCG_random_double(uint64_t *seed);
void initialize(int n, int *nlist, int *family, uint64_t *seed);
void damage_of_node(int n, const int *nlist, const int *family,
                    int *n_neigh, double *damage);
void damage_of_node_optimized(int m, int n, const int *nlist, const int *family,
                              int *n_neigh, double *damage);
void source_cpu(int m, int n, const int *nlist, const int *family,
                int *n_neigh_ref, double *damage_ref);
uint64_t production_calls(int variant);
#endif
