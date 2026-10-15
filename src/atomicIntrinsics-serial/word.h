#ifndef ATOMIC_INTRINSICS_WORD_H
#define ATOMIC_INTRINSICS_WORD_H
#include <cstdint>
#include <climits>
#include <cstddef>
static_assert(sizeof(int)==4 && sizeof(unsigned int)==4 && CHAR_BIT==8,
              "Source atomic words require 32 bits");
inline int word(uint32_t x, const int*) {
  return x <= INT_MAX ? int(x) : int(int64_t(x) - INT64_C(4294967296));
}
inline unsigned int word(uint32_t x, const unsigned int*) { return x; }
// PTX shl.b32 clamps the count to 32, not x86 modulo-count shifting.
inline uint32_t source_shift(size_t index) {
  return index < 32 ? (UINT32_C(1) << unsigned(index)) : 0;
}
#endif
