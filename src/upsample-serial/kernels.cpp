#include "kernels.h"
void upsample_forward_kernel(
    const float* __restrict__ x,
          float* __restrict__ out,
    uint64_t B, uint64_t C, uint64_t H, uint64_t W, 
    int block_size)
{
  
  auto img_size = H * W;
  auto N = B * C * img_size;
  auto H_out = H*2;
  auto W_out = W*2;
  auto img_out_size = H_out * W_out;

  for (uint64_t flat_idx = 0; flat_idx < N; flat_idx++) {
    auto b = flat_idx / (C * img_size);
    auto c = (flat_idx / img_size) % C;
    auto i = (flat_idx / W) % H;
    auto j = flat_idx % W;

    const float* xi = x + b * C * img_size + c * img_size + i * W + j;
    float* oi = out + b * C * img_out_size + c * img_out_size + 2 * i * W_out + 2 * j;

    float x_val = xi[0];

    for (int ii = 0; ii < 2; ii++) {
      for (int jj = 0; jj < 2; jj++) {
        oi[ii * W_out + jj] = x_val;
      }
    }
  }
}

void upsample_forward_kernel2(const float* __restrict x,
                                    float* __restrict out,
                              uint64_t B, uint64_t C, uint64_t H, uint64_t W,
                              int block_size)
{
  const uint64_t H_out = H * 2;
  const uint64_t W_out = W * 2;

  for (uint64_t bc = 0; bc < B * C; ++bc) {
    for (uint64_t in_y = 0; in_y < H; ++in_y) {
      for (uint64_t in_x = 0; in_x < W; ++in_x) {

        const uint64_t b = bc / C;
        const uint64_t c = bc % C;

        const float val = x[((b * C + c) * H + in_y) * W + in_x];

        const uint64_t out_base =
          ((b * C + c) * H_out + (in_y * 2)) * W_out + (in_x * 2);

        float* o = out + out_base;
        o[0] = val;
        o[1] = val;
        o[W_out] = val;
        o[W_out + 1] = val;
      }
    }
  }
}


void upsample_backward_kernel(
    const float* __restrict__ dout,
          float* __restrict__ dx,
    uint64_t B, uint64_t C, uint64_t H, uint64_t W,
    int block_size)
{
  auto img_in_size = H * W;
  auto N = B * C * img_in_size;
  auto H_out = H*2;
  auto W_out = W*2;
  auto img_out_size = H_out * W_out;

  for (uint64_t flat_idx = 0; flat_idx < N; flat_idx++) {

    auto b = flat_idx / (C * img_in_size);
    auto c = (flat_idx / img_in_size) % C;
    auto i = (flat_idx / W) % H;
    auto j = flat_idx % W;

    // move pointers
    float* dxi = dx + b * C * img_in_size + c * img_in_size + i * W + j;
    const float* di = dout + b * C * img_out_size + c * img_out_size + 2 * i * W_out + 2 * j;

    float dout_sum = 0.0f;
    for (int ii = 0; ii < 2; ii++) {
      for (int jj = 0; jj < 2; jj++) {
        dout_sum += di[ii * W_out + jj];
      }
    }
    dxi[0] = dout_sum;
  }
}

void upsample_backward_kernel2(
    const float* __restrict__ dout,
          float* __restrict__ dx,
    uint64_t B, uint64_t C, uint64_t H, uint64_t W,
    int block_size)
{
  auto W_out = W * 2;
  auto H_out = H * 2;

  for (uint64_t bc = 0; bc < B * C; ++bc) {
    for (uint64_t in_y = 0; in_y < H; ++in_y) {
      for (uint64_t in_x = 0; in_x < W; ++in_x) {

        const uint64_t b = bc / C;
        const uint64_t c = bc % C;

        // Base pointer into dout for this thread's 2x2 tile
        const auto out_base = b * (C * H_out * W_out)
                                + c * (H_out * W_out)
                                + (in_y * 2) * W_out
                                + (in_x * 2);

        auto row0 = dout + out_base;
        auto row1 = row0 + W_out;
        auto grad = row0[0] + row0[1] + row1[0] + row1[1];

        dx[(b * C  + c) * H * W + in_y * W + in_x] = grad;
      }
    }
  }
}

void upsample_forward1(
    float* out,
    const float* x,
    int B, int C, int H, int W,
    int block_size)
{
  upsample_forward_kernel(x, out, B, C, H, W, block_size);
}

void upsample_forward2(
    float* out,
    const float* x,
    int B, int C, int H, int W,
    int block_size_x,
    int block_size_y)
{
  int block_size = block_size_x * block_size_y;
  upsample_forward_kernel2(x, out, B, C, H, W, block_size);
}

void upsample_backward1(
    float* dx,
    const float* dout,
    int B, int C, int H, int W,
    int block_size)
{
  upsample_backward_kernel(dout, dx, B, C, H, W, block_size);
}

void upsample_backward2(
    float* dx,
    const float* dout,
    int B, int C, int H, int W,
    int block_size_x,
    int block_size_y)
{
  int block_size = block_size_x * block_size_y;
  upsample_backward_kernel2(dout, dx, B, C, H, W, block_size);
}
