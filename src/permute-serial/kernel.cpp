#include "permute.h"
static uint64_t call_count=0;
static int ceil_div(int a,int b){return (a+b-1)/b;}
uint64_t permute_calls(){return call_count;}
void permute (float* out, const float* inp,
    int B, int T, int C, int NH,
    const int block_size) {
  ++call_count;
  // inp is (B, T, 3C) QKV
  int d = C / NH; // head size (HS)

  // permute and separate inp from (B, T, 3, NH, HS) to 3X (B, NH, T, HS)
  float *Q, *K, *V;
  Q = out + 0 * B * T * C;
  K = out + 1 * B * T * C;
  V = out + 2 * B * T * C;
  int total_threads = B * T * C;
  int num_blocks = ceil_div(total_threads, block_size);
  //permute_kernel<<<num_blocks, block_size>>>(q, k, v, inp, B, T, NH, HS);
  (void)num_blocks;
  for (int idx = 0; idx < B * T * C; idx++) { 
    // Q[b][nh_][n][d_] = inp[b][n][0][nh_][d_]
    int b = idx / (C * T);
    int rest = idx % (C * T);
    int nh_ = rest / (T * d);
    rest = rest % (T * d);
    int n = rest / d;
    int d_ = rest % d;

    int inp_idx = \
            (b * T * 3 * C)
            +   (n * 3 * C)
            +       (0 * C)
            +          (nh_ * d)
            +                d_;

    Q[idx] = inp[inp_idx];
    K[idx] = inp[inp_idx + C];
    V[idx] = inp[inp_idx + 2 * C];
  }
}
