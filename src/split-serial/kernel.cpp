/* Copyright 1993-2010 NVIDIA Corporation. All rights reserved.
 * See main.cpp and original associated NVIDIA EULA notice. */
#include "split.h"
static std::uint64_t calls;
// Exact source predicate-prefix/rank/scatter/gather, all four persistent stages.
void split_blocks(unsigned int *out, int n)
{
  for (int base = 0; base < n; base += 512) {
    unsigned int scratch[512];
    for (unsigned shift = 0; shift < 4; ++shift) {
      unsigned zeros = 0;
      for (unsigned j = 0; j < 512; ++j)
        zeros += !((out[base+j] >> shift) & 1u);
      unsigned true_prefix = 0;
      for (unsigned j = 0; j < 512; ++j) {
        unsigned key = out[base+j];
        bool predicate = !((key >> shift) & 1u);
        unsigned rank = predicate ? true_prefix : zeros+j-true_prefix;
        scratch[rank] = key;
        true_prefix += predicate;
      }
      for (unsigned j = 0; j < 512; ++j) out[base+j] = scratch[j];
    }
  }
  ++calls;
}
std::uint64_t split_calls(){return calls;}
