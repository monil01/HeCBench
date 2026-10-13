#pragma once
#include "constants.hpp"
#include <cstddef>
#include <limits>

inline constexpr uint64_t MOD = 0xffffffff00000001ULL;
// Preserve CUDA's noncanonical representatives and unsigned wraparound.
inline uint64_t add(uint64_t a, uint64_t b) {
  if (b >= MOD) b -= MOD;
  uint64_t r = a + b;
  uint64_t correction = a > UINT64_MAX - b ? 0xffffffffULL : 0;
  uint64_t s = r + correction;
  return s + (r > UINT64_MAX - correction ? 0xffffffffULL : 0);
}
inline uint64_t mul(uint64_t a, uint64_t b) {
  // Vector multiplication in CUDA does not canonicalize either input.
  unsigned __int128 product = static_cast<unsigned __int128>(a) * b;
  uint64_t lo = static_cast<uint64_t>(product);
  uint64_t hi = static_cast<uint64_t>(product >> 64);
  uint64_t d = hi >> 32, c = hi & 0xffffffffULL;
  uint64_t r = lo - d;
  r -= lo < d ? 0xffffffffULL : 0;
  uint64_t tail = (c << 32) - c;
  uint64_t s = r + tail;
  return s + (r > UINT64_MAX - tail ? 0xffffffffULL : 0);
}
inline uint64_t exp_acc(unsigned m, uint64_t base, uint64_t tail) {
  for (unsigned i = 0; i < m; ++i) base = mul(base, base);
  return mul(base, tail);
}
inline uint64_t sbox(uint64_t x) {
  uint64_t x2 = mul(x, x), x4 = mul(x2, x2);
  return mul(x, mul(x2, x4));
}
inline uint64_t inv_sbox(uint64_t x) {
  uint64_t t1 = mul(x, x), t2 = mul(t1, t1);
  uint64_t t3 = exp_acc(3, t2, t2);
  uint64_t t4 = exp_acc(6, t3, t3);
  uint64_t t5 = exp_acc(12, t4, t4);
  uint64_t t6 = exp_acc(6, t5, t3);
  uint64_t t7 = exp_acc(31, t6, t6);
  uint64_t a = mul(t6, mul(t7, t7));
  a = mul(a, a);
  a = mul(a, a);
  uint64_t b = mul(mul(t1, t2), x);
  return mul(a, b);
}
inline void mds(const uint64_t* state, uint64_t* out) {
  for (unsigned row = 0; row < 12; ++row) {
    uint64_t groups[3];
    for (unsigned g = 0; g < 3; ++g) {
      uint64_t v[4];
      for (unsigned j = 0; j < 4; ++j)
        v[j] = mul(state[g * 4 + j], MDS[row * 12 + g * 4 + j]);
      groups[g] = add(add(v[0], v[1]), add(v[2], v[3]));
    }
    out[row] = add(groups[2], add(groups[0], groups[1]));
  }
}
inline void permutation(uint64_t* state) {
  uint64_t scratch[12], mixed[12];
  for (unsigned round = 0; round < 7; ++round) {
    for (unsigned i = 0; i < 12; ++i) scratch[i] = sbox(state[i]);
    mds(scratch, mixed);
    for (unsigned i = 0; i < 12; ++i)
      scratch[i] = inv_sbox(add(mixed[i], ARK1[round * 12 + i]));
    mds(scratch, mixed);
    for (unsigned i = 0; i < 12; ++i)
      state[i] = add(mixed[i], ARK2[round * 12 + i]);
  }
}
inline void merge(const uint64_t* input, uint64_t* output) {
  uint64_t state[12] = {};
  for (unsigned i = 0; i < 8; ++i) state[i] = input[i];
  state[11] = 8;
  permutation(state);
  for (unsigned i = 0; i < 4; ++i) output[i] = state[i];
}
// General hash helper retained from CUDA, although the benchmark calls merge.
inline void hash_elements(const uint64_t* input, size_t count, uint64_t* output) {
  uint64_t state[12] = {};
  state[11] = count % MOD;
  size_t lane = 0;
  for (size_t j = 0; j < count; ++j) {
    state[lane] = add(state[lane], input[j]);
    if (++lane == 8) { permutation(state); lane = 0; }
  }
  if (lane) permutation(state);
  for (unsigned i = 0; i < 4; ++i) output[i] = state[i];
}
inline void merklize(const uint64_t* leaves, uint64_t* intermediates, size_t n) {
  // Exact source indexing: inputs advance by DIGEST_SIZE >> 1 (=2).
  // Node zero is unused; the root is node one. All N-1 nodes are computed.
  size_t offset = n >> 1;
  for (size_t idx = 0; idx < offset; ++idx)
    merge(leaves + idx * 2, intermediates + (offset + idx) * 4);
  for (offset >>= 1; offset; offset >>= 1)
    for (size_t idx = 0; idx < offset; ++idx)
      merge(intermediates + (offset << 1) * 4 + idx * 2,
            intermediates + (offset + idx) * 4);
}
