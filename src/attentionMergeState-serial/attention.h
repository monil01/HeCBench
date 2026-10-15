#ifndef ATTENTION_MERGE_SERIAL_H
#define ATTENTION_MERGE_SERIAL_H
#include <cstdint>
#include <cstddef>
#include <cstring>

// Scalar storage adapter for CUDA's existing BF16 instantiation. Finite RNE;
// NaNs remain quiet NaNs, without claiming CUDA-specific NaN payload parity.
struct BFloat16 {
  uint16_t bits;
  BFloat16() : bits(0) {}
  explicit BFloat16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7fffffffU) > 0x7f800000U) bits = (uint16_t)((u >> 16) | 0x40U);
    else bits = (uint16_t)((u + 0x7fffU + ((u >> 16) & 1U)) >> 16);
  }
  operator float() const {
    uint32_t u = (uint32_t)bits << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
  }
};
static_assert(sizeof(float)==4 && sizeof(_Float16)==2 && sizeof(BFloat16)==2,
              "Source FP32/FP16/BF16 storage sizes required");
size_t scalar_size(int dtype);
float read_scalar(const void *p, size_t i, int dtype);
void fill_data(void *p, uint64_t n, float low, float high, uint32_t seed, int dtype);
void merge_states(int dtype, int variant, void *output, const void *prefix, const void *suffix,
                  float *lse, const float *plse, const float *slse,
                  uint64_t tokens, uint32_t heads, uint32_t dimension);
void source_cpu(int dtype, void *output, const void *prefix, const void *suffix,
                float *lse, const float *plse, const float *slse,
                uint64_t tokens, uint32_t heads, uint32_t dimension);
uint64_t call_count(int dtype, int variant);
// Capture is an observer only, invoked outside all timed production loops.
void observe(const char *root, uint64_t tokens, uint32_t heads, uint32_t dim,
             int dtype, const char *stage, const char *field, const void *p, size_t bytes);
#endif
