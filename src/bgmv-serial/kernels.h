
// Modified 2026-10-15: literal OMP work with canonical scalar worker/reduction
// phases. Original OMP leaves partition and FP32 reduction order unspecified.
#include "half.h"

// ============================================================
// BGMV-Shrink kernel
//
//   output[token, r] += scaling * sum_k( input[token, k] * W[lora_id, r, k] )
//   where lora_id = lora_indices[token]
//
//   input  : [num_tokens, hidden_size]   (fp16)
//   weight : [num_loras,  lora_rank, hidden_size]  (fp16)
//   output : [num_tokens, lora_rank]     (fp32, accumulated)
//   lora_indices : [num_tokens]          (int32)
// ============================================================
void bgmv_shrink_kernel(
    float*        output,          // [num_tokens, lora_rank]
    const half* __restrict__ input,        // [num_tokens, hidden_size]
    const half* __restrict__ weights,      // [num_loras, lora_rank, hidden_size]
    const int*    __restrict__ lora_indices, // [num_tokens]
    int           num_tokens,
    int           hidden_size,
    int           lora_rank,
    float         scaling,
    int           block_size)
{
    // Each team computes one output element
    for (int rank_idx = 0; rank_idx < lora_rank; rank_idx++) {
      for (int token_idx = 0; token_idx < num_tokens; token_idx++) {
            int lora_id = lora_indices[token_idx];
            
            // inputs: [num_tokens, hidden_size] -> inputs[token_idx, :]
            const half* inp = input + token_idx * hidden_size;
            
            // weights: [num_loras, lora_rank, hidden_size] -> weights[lora_id, rank_idx, :]
            const half* wt = weights + lora_id * lora_rank * hidden_size
                                        + rank_idx * hidden_size;
            
            float partial[1024];
            for (int lane = 0; lane < block_size; ++lane) {
                float acc = 0.0f;
                const int base = hidden_size / block_size, extra = hidden_size % block_size;
                const int first = lane * base + (lane < extra ? lane : extra);
                const int last = first + base + (lane < extra);
                for (int k = first; k < last; ++k)
                    acc += float(inp[k]) * float(wt[k]);
                partial[lane] = acc;
            }
            // All worker partials published before the canonical adjacent tree.
            for (int step = 1; step < block_size; step *= 2)
                for (int lane = 0; lane < block_size; lane += 2 * step)
                    partial[lane] += partial[lane + step];
            float acc = partial[0];
            
            output[token_idx * lora_rank + rank_idx] += scaling * acc;
        }
    }
}

// ============================================================
// BGMV-Expand kernel
//
//   output[token, n] = sum_r(input[token, r] * W[lora_id, n, r])
//                      + (add_to_output ? outputs[token, n] : 0)
//   where lora_id = lora_indices[token]
//
//   input  : [num_tokens, lora_rank]     (fp32)
//   weight : [num_loras,  hidden_size, lora_rank]  (fp16)
//   output : [num_tokens, hidden_size]   (fp16)
// ============================================================
void bgmv_expand_kernel(
    half*       output,          // [num_tokens, hidden_size]
    const float*  input,           // [num_tokens, lora_rank]
    const half* weights,         // [num_loras, hidden_size, lora_rank]
    const int*    lora_indices,    // [num_tokens]
    int           num_tokens,
    int           hidden_size,
    int           lora_rank,
    bool          add_to_output,
    int           block_size)
{
    for (int hidden_idx = 0; hidden_idx < hidden_size; hidden_idx++) {
      for (int token_idx = 0; token_idx < num_tokens; token_idx++) {
            int lora_id = lora_indices[token_idx];
            
            // inputs: [num_tokens, lora_rank] -> inputs[token_idx, :]
            const float* inp = input + token_idx * lora_rank;
            
            // weights: [num_loras, hidden_size, lora_rank] -> weights[lora_id, hidden_idx, :]
            const half* wt = weights + lora_id * hidden_size * lora_rank
                                         + hidden_idx * lora_rank;
            
            // Each thread processes a chunk of the dot product
            float partial[1024];
            for (int lane = 0; lane < block_size; ++lane) {
                float acc = 0.0f;
                const int base = lora_rank / block_size, extra = lora_rank % block_size;
                const int first = lane * base + (lane < extra ? lane : extra);
                const int last = first + base + (lane < extra);
                for (int r = first; r < last; ++r)
                    acc += inp[r] * float(wt[r]);
                partial[lane] = acc;
            }
            // Includes every requested empty worker and every FP32 combine.
            for (int step = 1; step < block_size; step *= 2)
                for (int lane = 0; lane < block_size; lane += 2 * step)
                    partial[lane] += partial[lane + step];
            float acc = partial[0];
            
            int out_idx = token_idx * hidden_size + hidden_idx;
            float prev = add_to_output ? float(output[out_idx]) : 0.f;
            
            output[out_idx] = half(prev + acc);
        }
    }
}

// Host-side launchers
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((noinline,noipa))
#endif
void launch_bgmv_shrink(float* output,
                        const half* input,
                        const half* weights,
                        const int*    lora_indices,
                        int num_tokens, int hidden_size, int lora_rank, float scaling,
                        bool vectorize, int block_size)
{
  bgmv_shrink_kernel(
    output, input, weights, lora_indices,
    num_tokens, hidden_size, lora_rank, scaling, block_size);
}

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((noinline,noipa))
#endif
void launch_bgmv_expand(half* output,
                        const float*  input,
                        const half* weights,
                        const int*    lora_indices,
                        int num_tokens, int hidden_size, int lora_rank,
                        bool add_to_output, int block_size)
{
  bgmv_expand_kernel(
      output, input, weights, lora_indices,
      num_tokens, hidden_size, lora_rank, add_to_output, block_size);
}
