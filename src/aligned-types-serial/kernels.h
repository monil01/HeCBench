#pragma once
#include "types.h"
// Concrete overloads preserve typed assignment; separate TU/no LTO retains calls.
#define COPY_DECL(T) void copyElements(T *output, const T *input, int count);
COPY_DECL(uchar_misaligned)
COPY_DECL(ushort_misaligned)
COPY_DECL(uchar4_misaligned)
COPY_DECL(uint_aligned)
COPY_DECL(uint2_misaligned)
COPY_DECL(uint3_misaligned)
COPY_DECL(uint4_misaligned)
COPY_DECL(uint8_misaligned)
COPY_DECL(uchar4_aligned)
COPY_DECL(uint2_aligned)
COPY_DECL(uint3_aligned)
COPY_DECL(uint4_aligned)
COPY_DECL(uint8_aligned)
#undef COPY_DECL
