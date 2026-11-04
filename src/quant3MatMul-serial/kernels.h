#pragma once
#include <cmath>
#include <cstdint>
// Plain serial lowering of the original two CUDA arithmetic paths.
using half = _Float16;
struct half2 { half x, y; };
static_assert(sizeof(half)==2 && sizeof(half2)==4,"binary16 storage required");
static half2 half2_from_float(float x) { return {half(x),half(x)}; }
static half2 half2_fma(half2 a,half2 b,half2 c) {
  return {half(std::fma(double(a.x),double(b.x),double(c.x))),
          half(std::fma(double(a.y),double(b.y),double(c.y)))};
}
const int BLOCKWIDTH  = 256;
const int BLOCKHEIGHT =  24;

static uint32_t as_unsigned(uint32_t word) { return word; }

template <typename scalar_t>
static void quant3_float_tile(
    const  scalar_t* __restrict__ vec,
    const  uint32_t* __restrict__ mat,
           scalar_t* __restrict__ mul,
    const  scalar_t* __restrict__ scales,
    const  scalar_t* __restrict__ zeros,
    int height,
    int width, int tile, int column
)
{
  int row = BLOCKHEIGHT * tile;
  int col = column;
  //if (row >= height || col >= width) return;

  scalar_t blockvec[BLOCKWIDTH];
  for (int lane=0; lane<BLOCKWIDTH; ++lane) blockvec[lane] = vec[tile * BLOCKWIDTH + lane];

  scalar_t scale = scales[col];
  scalar_t zero = zeros[col];

  scalar_t res = 0;
  int i = width * row + col;
  int k = 0;

  unsigned int tmp1, tmp2, tmp;



  while (k < BLOCKWIDTH) { //while (k < min(height, BLOCKWIDTH)) {
    tmp1 = as_unsigned(mat[i]);
    res += (scale * scalar_t((tmp1 >>  0) & 0x7) - zero) * blockvec[k + 0];
    res += (scale * scalar_t((tmp1 >>  3) & 0x7) - zero) * blockvec[k + 1];
    res += (scale * scalar_t((tmp1 >>  6) & 0x7) - zero) * blockvec[k + 2];
    res += (scale * scalar_t((tmp1 >>  9) & 0x7) - zero) * blockvec[k + 3];
    res += (scale * scalar_t((tmp1 >> 12) & 0x7) - zero) * blockvec[k + 4];
    res += (scale * scalar_t((tmp1 >> 15) & 0x7) - zero) * blockvec[k + 5];
    res += (scale * scalar_t((tmp1 >> 18) & 0x7) - zero) * blockvec[k + 6];
    res += (scale * scalar_t((tmp1 >> 21) & 0x7) - zero) * blockvec[k + 7];
    res += (scale * scalar_t((tmp1 >> 24) & 0x7) - zero) * blockvec[k + 8];
    res += (scale * scalar_t((tmp1 >> 27) & 0x7) - zero) * blockvec[k + 9];
    i += width;
    tmp2 = as_unsigned(mat[i]);
    tmp = (tmp1 >> 30) | ((tmp2 << 2) & 0x4);
    tmp2 >>= 1;
    res += (scale * scalar_t(tmp) - zero) * blockvec[k + 10];
    k += 11;
    res += (scale * scalar_t((tmp2 >>  0) & 0x7) - zero) * blockvec[k + 0];
    res += (scale * scalar_t((tmp2 >>  3) & 0x7) - zero) * blockvec[k + 1];
    res += (scale * scalar_t((tmp2 >>  6) & 0x7) - zero) * blockvec[k + 2];
    res += (scale * scalar_t((tmp2 >>  9) & 0x7) - zero) * blockvec[k + 3];
    res += (scale * scalar_t((tmp2 >> 12) & 0x7) - zero) * blockvec[k + 4];
    res += (scale * scalar_t((tmp2 >> 15) & 0x7) - zero) * blockvec[k + 5];
    res += (scale * scalar_t((tmp2 >> 18) & 0x7) - zero) * blockvec[k + 6];
    res += (scale * scalar_t((tmp2 >> 21) & 0x7) - zero) * blockvec[k + 7];
    res += (scale * scalar_t((tmp2 >> 24) & 0x7) - zero) * blockvec[k + 8];
    res += (scale * scalar_t((tmp2 >> 27) & 0x7) - zero) * blockvec[k + 9];
    i += width;
    tmp1 = as_unsigned(mat[i]);
    tmp = (tmp2 >> 30) | ((tmp1 << 1) & 0x6);
    tmp1 >>= 2;
    res += (scale * scalar_t(tmp) - zero) * blockvec[k + 10];
    k += 11;
    res += (scale * scalar_t((tmp1 >>  0) & 0x7) - zero) * blockvec[k + 0];
    res += (scale * scalar_t((tmp1 >>  3) & 0x7) - zero) * blockvec[k + 1];
    res += (scale * scalar_t((tmp1 >>  6) & 0x7) - zero) * blockvec[k + 2];
    res += (scale * scalar_t((tmp1 >>  9) & 0x7) - zero) * blockvec[k + 3];
    res += (scale * scalar_t((tmp1 >> 12) & 0x7) - zero) * blockvec[k + 4];
    res += (scale * scalar_t((tmp1 >> 15) & 0x7) - zero) * blockvec[k + 5];
    res += (scale * scalar_t((tmp1 >> 18) & 0x7) - zero) * blockvec[k + 6];
    res += (scale * scalar_t((tmp1 >> 21) & 0x7) - zero) * blockvec[k + 7];
    res += (scale * scalar_t((tmp1 >> 24) & 0x7) - zero) * blockvec[k + 8];
    res += (scale * scalar_t((tmp1 >> 27) & 0x7) - zero) * blockvec[k + 9];
    i += width;
    k += 10;
  }

  mul[col] += res;
}


static void quant3_half_tile(
    const  half2* __restrict__ vec,
    const  uint32_t* __restrict__ mat,
           float* __restrict__ mul,
    const  float* __restrict__ scales,
    const  float* __restrict__ zeros,
    int height,
    int width, int tile, int column
)
{
  const int blockwidth2 = BLOCKWIDTH / 2;

  int row = BLOCKHEIGHT * tile;
  int col = column;

  half2 blockvec[blockwidth2];
  for (int lane=0; lane<blockwidth2; ++lane) blockvec[lane] = vec[tile * blockwidth2 + lane];
  // CUDA's 32 identical shared replicas contain the same 64 decoded pairs.
  half2 deq2[64];
  for (int val=0; val<64; ++val) deq2[val] = {half(val & 7), half(val >> 3)};
  half2 scale = half2_from_float(scales[col]);
  half2 zero = half2_from_float(-zeros[col]);

  int i = width * row + col;
  int k = 0;

  float res = 0;
  half2 res2;

  unsigned int tmp1, tmp2, tmp;



  while (k < blockwidth2) {
    res2 = {};
    tmp1 = as_unsigned(mat[i]);
    res2 = half2_fma(half2_fma(deq2[(tmp1 >>  0) & 0x3f], scale, zero), blockvec[k + 0], res2);
    res2 = half2_fma(half2_fma(deq2[(tmp1 >>  6) & 0x3f], scale, zero), blockvec[k + 1], res2);
    res2 = half2_fma(half2_fma(deq2[(tmp1 >> 12) & 0x3f], scale, zero), blockvec[k + 2], res2);
    res2 = half2_fma(half2_fma(deq2[(tmp1 >> 18) & 0x3f], scale, zero), blockvec[k + 3], res2);
    res2 = half2_fma(half2_fma(deq2[(tmp1 >> 24) & 0x3f], scale, zero), blockvec[k + 4], res2);
    i += width;
    tmp2 = as_unsigned(mat[i]);
    tmp = (tmp1 >> 30) | ((tmp2 << 2) & 0x3c);
    res2 = half2_fma(half2_fma(deq2[tmp], scale, zero), blockvec[k + 5], res2);
    tmp2 >>= 4;
    k += 6;
    res2 = half2_fma(half2_fma(deq2[(tmp2 >>  0) & 0x3f], scale, zero), blockvec[k + 0], res2);
    res2 = half2_fma(half2_fma(deq2[(tmp2 >>  6) & 0x3f], scale, zero), blockvec[k + 1], res2);
    res2 = half2_fma(half2_fma(deq2[(tmp2 >> 12) & 0x3f], scale, zero), blockvec[k + 2], res2);
    res2 = half2_fma(half2_fma(deq2[(tmp2 >> 18) & 0x3f], scale, zero), blockvec[k + 3], res2);
    i += width;
    tmp1 = as_unsigned(mat[i]);
    tmp = (tmp2 >> 24) | ((tmp1 << 4) & 0x30);
    res2 = half2_fma(half2_fma(deq2[tmp], scale, zero), blockvec[k + 4], res2);
    tmp1 >>= 2;
    k += 5;
    res2 = half2_fma(half2_fma(deq2[(tmp1 >>  0) & 0x3f], scale, zero), blockvec[k + 0], res2);
    res2 = half2_fma(half2_fma(deq2[(tmp1 >>  6) & 0x3f], scale, zero), blockvec[k + 1], res2);
    res2 = half2_fma(half2_fma(deq2[(tmp1 >> 12) & 0x3f], scale, zero), blockvec[k + 2], res2);
    res2 = half2_fma(half2_fma(deq2[(tmp1 >> 18) & 0x3f], scale, zero), blockvec[k + 3], res2);
    res2 = half2_fma(half2_fma(deq2[(tmp1 >> 24) & 0x3f], scale, zero), blockvec[k + 4], res2);
    i += width;
    k += 5;
    res += float(res2.x) + float(res2.y);
  }

  mul[col] += res;
}


static void quant3_float(const float* vec,const uint32_t* mat,float* out,
                         const float* scale,const float* zero,int height,int width) {
  for(int tile=0;tile<height/BLOCKHEIGHT;++tile)
    for(int col=0;col<width;++col)
      quant3_float_tile(vec,mat,out,scale,zero,height,width,tile,col);
}
static void quant3_half(const half2* vec,const uint32_t* mat,float* out,
                        const float* scale,const float* zero,int height,int width) {
  for(int tile=0;tile<height/BLOCKHEIGHT;++tile)
    for(int col=0;col<width;++col)
      quant3_half_tile(vec,mat,out,scale,zero,height,width,tile,col);
}
