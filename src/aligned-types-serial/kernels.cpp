// Original OMP runTest/CUDA testKernel typed assignment, not a byte-copy substitute.
#include "kernels.h"
#include <climits>
static_assert(CHAR_BIT == 8 && sizeof(unsigned short) == 2 &&
              sizeof(unsigned int) == 4, "Original source byte widths required");
#define COPY_IMPL(T) \
void copyElements(T *output, const T *input, int count) { \
  for (int pos = 0; pos < count; ++pos) output[pos] = input[pos]; \
}
COPY_IMPL(uchar_misaligned)
COPY_IMPL(ushort_misaligned)
COPY_IMPL(uchar4_misaligned)
COPY_IMPL(uint_aligned)
COPY_IMPL(uint2_misaligned)
COPY_IMPL(uint3_misaligned)
COPY_IMPL(uint4_misaligned)
COPY_IMPL(uint8_misaligned)
COPY_IMPL(uchar4_aligned)
COPY_IMPL(uint2_aligned)
COPY_IMPL(uint3_aligned)
COPY_IMPL(uint4_aligned)
COPY_IMPL(uint8_aligned)
#undef COPY_IMPL
