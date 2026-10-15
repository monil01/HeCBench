#include "attention.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
// Literal OMP algorithms; pragma removal and alias-safe scalar16-byte packs.
uint32_t xorshift32(uint32_t& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

float uint32_to_uniform(uint32_t x) {
    // Convert to (0,1)
    return (x >> 8) * 0x1.0p-24f;
}

template <typename T>
void uniform_fill_kernel(
    T* data,
    uint64_t n,
    float low,
    float high,
    uint32_t seed
) {
  for (uint64_t idx = 0; idx < n; idx++) {

    uint32_t rng = seed ^ idx;

    uint32_t r = xorshift32(rng);
    float u = uint32_to_uniform(r);
    float v = low + (high - low) * u;
    data[idx] = (T)v;
  }
}

// Helper functions to convert between different data types
// (float, half, bfloat16) for the merge attention states kernel.
template <typename T>
inline float to_float(T u) {
  return static_cast<float>(u);
}
template <typename T>
inline void from_float(T& d, float s) {
  d = T(s);
}

// Reference
// https://github.com/sgl-project/sgl-kernel/csrc/attention/merge_attn_states.cu
//
// Merges the attention states from prefix and suffix
// into the output tensor. NUM_TOKENS: n, NUM_HEADS: h, HEAD_SIZE: d
//
// @param output [n,h,d] The output tensor to store the merged attention states.
// @param prefix_output [n,h,d] The prefix attention states.
// @param suffix_output [n,h,d] The suffix attention states.
// @param lse [n,h] Optional tensor to store the log-sum-exp values.
// @param prefix_lse [n,h] The log-sum-exp values for the prefix attention states.
// @param suffix_lse [n,h] The log-sum-exp values for the suffix attention states.
//
//
// LSE(I) = log Sum(exp(q * ki)
// O(I) = Sum(exp(q * ki) / exp(LSE(I)) * vi)
//
// output
// exp(LSE(I))O(I) + exp(LSE(J))O(J)
// -----------------------------------
//    exp(LSE(I)) + exp(LSE(J))
//
// lse
// log(exp(LSE(I)) + exp(LSE(J)))
template <typename scalar_t>
void merge_attn_states_kernel(
          scalar_t* __restrict__ output,
    const scalar_t* __restrict__ prefix_output,
    const scalar_t* __restrict__ suffix_output,

          float* __restrict__ lse,
    const float* __restrict__ prefix_lse,
    const float* __restrict__ suffix_lse,

    const uint64_t num_tokens,
    const uint32_t num_heads,
    const uint32_t head_size)
{
    for (uint64_t t = 0; t < num_tokens; ++t) {
      for (uint32_t h = 0; h < num_heads; ++h) {
            const uint64_t lse_idx = t * num_heads + h;

            // exp(-inf)=0, exp(+inf)=NaN
            float p_lse = prefix_lse[lse_idx];
            float s_lse = suffix_lse[lse_idx];

            const float inf = std::numeric_limits<float>::infinity();
            if (p_lse == inf) p_lse = -inf;
            if (s_lse == inf) s_lse = -inf;

            // safe-softmax: subtract the element-wise maximum so that
            // numerical range under control.
            const float max_lse = std::max(p_lse, s_lse);

            const float p_lse_shifted = p_lse - max_lse;
            const float s_lse_shifted = s_lse - max_lse;

            const float p_exp = std::exp(p_lse_shifted); // prefix contribution
            const float s_exp = std::exp(s_lse_shifted); // suffix contribution
            const float out_se = p_exp + s_exp;          // normaliser

            // write merged log-sum-exp
            if (lse != nullptr) {
                lse[lse_idx] = std::log(out_se) + max_lse;
            }

            // compute the scales
            const float p_scale = p_exp / out_se;
            const float s_scale = s_exp / out_se;

            // write output
            const uint64_t base = t * num_heads * head_size + h * head_size;
            for (int d = 0; d < head_size; ++d) {
                float sum = to_float(prefix_output[base + d]) * p_scale +
                            to_float(suffix_output[base + d]) * s_scale;
                from_float(output[base + d], sum);
            }
        }
    }
}

template <typename scalar_t>
void merge_attn_states_kernel2(
          scalar_t* __restrict__ output,
    const scalar_t* __restrict__ prefix_output,
    const scalar_t* __restrict__ suffix_output,

          float* __restrict__ lse,
    const float* __restrict__ prefix_lse,
    const float* __restrict__ suffix_lse,

    const uint64_t num_tokens,
    const uint32_t num_heads,
    const uint32_t head_size)
{
  const uint32_t pack_size = 16 / sizeof(scalar_t);
  const uint32_t threads_per_head = head_size / pack_size;
  const uint64_t token_head_threads = num_tokens * num_heads * threads_per_head;
  const uint32_t NUM_THREADS = 128;
  const uint32_t grid = (token_head_threads + NUM_THREADS - 1) / NUM_THREADS;


  for (uint32_t bid = 0; bid < grid; ++bid) {
    for (uint32_t h = 0; h < NUM_THREADS; ++h) {
      const uint64_t global_idx = static_cast<uint64_t>(bid) * NUM_THREADS + h;
      if (global_idx < token_head_threads) {
        const uint64_t token_head_idx = global_idx / threads_per_head;
        const uint32_t pack_idx = global_idx % threads_per_head;

        const uint64_t token_idx = token_head_idx / num_heads;
        const uint32_t head_idx = token_head_idx % num_heads;

        const uint32_t pack_offset = pack_idx * pack_size;

        // [NUM_TOKENS, NUM_HEADS, HEAD_SIZE]
        const uint64_t head_offset = token_idx * num_heads * head_size + head_idx * head_size;
        const scalar_t* prefix_head_ptr = prefix_output + head_offset;
        const scalar_t* suffix_head_ptr = suffix_output + head_offset;
              scalar_t* output_head_ptr = output + head_offset;

        // [NUM_TOKENS, NUM_HEADS]
        const uint64_t lse_offset = token_idx * num_heads + head_idx;
        float p_lse = prefix_lse[lse_offset];
        float s_lse = suffix_lse[lse_offset];
        p_lse = std::isinf(p_lse) ? -std::numeric_limits<float>::infinity() : p_lse;
        s_lse = std::isinf(s_lse) ? -std::numeric_limits<float>::infinity() : s_lse;

        const float max_lse = fmaxf(p_lse, s_lse);
        p_lse = p_lse - max_lse;
        s_lse = s_lse - max_lse;
        const float p_se = expf(p_lse);
        const float s_se = expf(s_lse);
        const float out_se = p_se + s_se;
        const float p_scale = p_se / out_se;
        const float s_scale = s_se / out_se;

        if (pack_offset < head_size) {
          scalar_t p_out_pack[pack_size], s_out_pack[pack_size], o_out_pack[pack_size];
          std::memcpy(p_out_pack, prefix_head_ptr + pack_offset, 16);
          std::memcpy(s_out_pack, suffix_head_ptr + pack_offset, 16);

          for (uint32_t i = 0; i < pack_size; ++i) {
            // Always use float for FMA to keep high precision.
            // half(uint32_t16_t), bfloat16, float -> float.
            const float p_out_f = to_float(p_out_pack[i]);
            const float s_out_f = to_float(s_out_pack[i]);

            // fma: a * b + c = p_out_f * p_scale + (s_out_f * s_scale)
            const float o_out_f = p_out_f * p_scale + (s_out_f * s_scale);

            // float -> half(uint32_t16_t), bfloat16, float.
            from_float(o_out_pack[i], o_out_f);
          }

          std::memcpy(output_head_ptr + pack_offset, o_out_pack, 16);
        }
        // We only need to write to lse once per head.
        if (lse != nullptr && pack_idx == 0) {
          float out_lse = logf(out_se) + max_lse;
          lse[lse_offset] = out_lse;
        }
      }
    }
  }
}


static uint64_t calls[3][2] = {};
size_t scalar_size(int dtype) { return dtype == 0 ? 4 : 2; }
float read_scalar(const void *p, size_t i, int dtype) {
  if (dtype == 0) return ((const float*)p)[i];
  if (dtype == 1) return (float)((const _Float16*)p)[i];
  return (float)((const BFloat16*)p)[i];
}
uint64_t call_count(int dtype, int variant) { return calls[dtype][variant]; }
void fill_data(void *p, uint64_t n, float low, float high, uint32_t seed, int dtype) {
  if (dtype == 0) uniform_fill_kernel((float*)p, n, low, high, seed);
  else if (dtype == 1) uniform_fill_kernel((_Float16*)p, n, low, high, seed);
  else uniform_fill_kernel((BFloat16*)p, n, low, high, seed);
}
void merge_states(int dtype, int variant, void *output, const void *prefix, const void *suffix,
                  float *lse, const float *plse, const float *slse,
                  uint64_t tokens, uint32_t heads, uint32_t dimension) {
  if (dtype < 0 || dtype > 2 || variant < 0 || variant > 1 || (dtype == 2 && variant == 0))
    throw std::runtime_error("Undefined source family");
  ++calls[dtype][variant];
  if (variant == 0) {
    if (dtype == 0) merge_attn_states_kernel((float*)output, (const float*)prefix, (const float*)suffix, lse, plse, slse, tokens, heads, dimension);
    else merge_attn_states_kernel((_Float16*)output, (const _Float16*)prefix, (const _Float16*)suffix, lse, plse, slse, tokens, heads, dimension);
  } else {
    if (dtype == 0) merge_attn_states_kernel2((float*)output, (const float*)prefix, (const float*)suffix, lse, plse, slse, tokens, heads, dimension);
    else if (dtype == 1) merge_attn_states_kernel2((_Float16*)output, (const _Float16*)prefix, (const _Float16*)suffix, lse, plse, slse, tokens, heads, dimension);
    else merge_attn_states_kernel2((BFloat16*)output, (const BFloat16*)prefix, (const BFloat16*)suffix, lse, plse, slse, tokens, heads, dimension);
  }
}
