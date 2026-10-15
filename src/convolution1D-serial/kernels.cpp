#include "kernels.h"

unsigned long long physical_calls[3] = {0,0,0};
// Literal OMP source kernels with explicit logical teams/lanes and load barrier
// phases; BSD-3-Clause. No new templates: all three templates exist in source.

template<typename T, int BLOCK_SIZE>
void conv1d(const T * __restrict__ mask,
            const T * __restrict__ in,
                  T * __restrict__ out,
            const int input_width,
            const int mask_width)
{
  ++physical_calls[0];
  for (int i = 0; i < input_width; i++) {
    int start = i - mask_width / 2;
    T s = 0;
    for (int j = 0; j < mask_width; j++) {
      if (start + j >= 0 && start + j < input_width) {
        s += in[start + j] * mask[j];
      }
    }
    out[i] = s;
  }
}

template<typename T, int BLOCK_SIZE>
void conv1d_tiled(const T *__restrict__ mask,
                  const T *__restrict__ in,
                        T *__restrict__ out,
                  const int input_width,
                  const int mask_width)
{
  ++physical_calls[1];
  for (int bid = 0; bid < input_width / BLOCK_SIZE; ++bid) {
    T tile[BLOCK_SIZE + MAX_MASK_WIDTH - 1];
    const int dim = BLOCK_SIZE;
    // Publication phase: EVERY source logical lane performs all halo/center loads.
    for (int lid = 0; lid < dim; ++lid) {
      int n = mask_width / 2;
      int halo_left = (bid - 1) * dim + lid;
      if (lid >= dim - n)
         tile[lid - (dim - n)] = halo_left < 0 ? 0 : in[halo_left];
      tile[n + lid] = in[bid * dim + lid];
      int halo_right = (bid + 1) * dim + lid;
      if (lid < n)
         tile[lid + dim + n] = halo_right >= input_width ? 0 : in[halo_right];
    }
    // Source barrier: all tile writes above finish before ANY consumption.
    for (int lid = 0; lid < dim; ++lid) {
      int i = bid * dim + lid;
      T s = 0;
      for (int j = 0; j < mask_width; j++)
        s += tile[lid + j] * mask[j];
      out[i] = s;
    }
  }
}
template<typename T, int BLOCK_SIZE>
void conv1d_tiled_caching(const T *__restrict__ mask,
                          const T *__restrict__ in,
                                T *__restrict__ out,
                          const int input_width,
                          const int mask_width)
{
  ++physical_calls[2];
  for (int bid = 0; bid < input_width / BLOCK_SIZE; ++bid) {
    T tile[BLOCK_SIZE];
    const int dim = BLOCK_SIZE;
    for (int lid = 0; lid < dim; ++lid) {
      int i = bid * dim + lid;
      tile[lid] = in[i];
    }
    // Source barrier separates the complete tile load from all lane reads.
    for (int lid = 0; lid < dim; ++lid) {
      int i = bid * dim + lid;
      int this_tile_start = bid * dim;
      int next_tile_start = (bid + 1) * dim;
      int start = i - (mask_width / 2);
      T s = 0;
      for (int j = 0; j < mask_width; j++) {
        int in_index = start + j;
        if (in_index >= 0 && in_index < input_width) {
          if (in_index >= this_tile_start && in_index < next_tile_start) {
            s += tile[lid + j - (mask_width / 2)] * mask[j];
          } else {
            s += in[in_index] * mask[j];
          }
        }
      }
      out[i] = s;
    }
  }
}

template void conv1d<double,64>(const double*,const double*,double*,int,int);
template void conv1d<double,128>(const double*,const double*,double*,int,int);
template void conv1d<double,256>(const double*,const double*,double*,int,int);
template void conv1d<double,512>(const double*,const double*,double*,int,int);
template void conv1d<double,1024>(const double*,const double*,double*,int,int);
template void conv1d<float,64>(const float*,const float*,float*,int,int);
template void conv1d<float,128>(const float*,const float*,float*,int,int);
template void conv1d<float,256>(const float*,const float*,float*,int,int);
template void conv1d<float,512>(const float*,const float*,float*,int,int);
template void conv1d<float,1024>(const float*,const float*,float*,int,int);
template void conv1d<int16_t,64>(const int16_t*,const int16_t*,int16_t*,int,int);
template void conv1d<int16_t,128>(const int16_t*,const int16_t*,int16_t*,int,int);
template void conv1d<int16_t,256>(const int16_t*,const int16_t*,int16_t*,int,int);
template void conv1d<int16_t,512>(const int16_t*,const int16_t*,int16_t*,int,int);
template void conv1d<int16_t,1024>(const int16_t*,const int16_t*,int16_t*,int,int);
template void conv1d_tiled<double,64>(const double*,const double*,double*,int,int);
template void conv1d_tiled<double,128>(const double*,const double*,double*,int,int);
template void conv1d_tiled<double,256>(const double*,const double*,double*,int,int);
template void conv1d_tiled<double,512>(const double*,const double*,double*,int,int);
template void conv1d_tiled<double,1024>(const double*,const double*,double*,int,int);
template void conv1d_tiled<float,64>(const float*,const float*,float*,int,int);
template void conv1d_tiled<float,128>(const float*,const float*,float*,int,int);
template void conv1d_tiled<float,256>(const float*,const float*,float*,int,int);
template void conv1d_tiled<float,512>(const float*,const float*,float*,int,int);
template void conv1d_tiled<float,1024>(const float*,const float*,float*,int,int);
template void conv1d_tiled<int16_t,64>(const int16_t*,const int16_t*,int16_t*,int,int);
template void conv1d_tiled<int16_t,128>(const int16_t*,const int16_t*,int16_t*,int,int);
template void conv1d_tiled<int16_t,256>(const int16_t*,const int16_t*,int16_t*,int,int);
template void conv1d_tiled<int16_t,512>(const int16_t*,const int16_t*,int16_t*,int,int);
template void conv1d_tiled<int16_t,1024>(const int16_t*,const int16_t*,int16_t*,int,int);
template void conv1d_tiled_caching<double,64>(const double*,const double*,double*,int,int);
template void conv1d_tiled_caching<double,128>(const double*,const double*,double*,int,int);
template void conv1d_tiled_caching<double,256>(const double*,const double*,double*,int,int);
template void conv1d_tiled_caching<double,512>(const double*,const double*,double*,int,int);
template void conv1d_tiled_caching<double,1024>(const double*,const double*,double*,int,int);
template void conv1d_tiled_caching<float,64>(const float*,const float*,float*,int,int);
template void conv1d_tiled_caching<float,128>(const float*,const float*,float*,int,int);
template void conv1d_tiled_caching<float,256>(const float*,const float*,float*,int,int);
template void conv1d_tiled_caching<float,512>(const float*,const float*,float*,int,int);
template void conv1d_tiled_caching<float,1024>(const float*,const float*,float*,int,int);
template void conv1d_tiled_caching<int16_t,64>(const int16_t*,const int16_t*,int16_t*,int,int);
template void conv1d_tiled_caching<int16_t,128>(const int16_t*,const int16_t*,int16_t*,int,int);
template void conv1d_tiled_caching<int16_t,256>(const int16_t*,const int16_t*,int16_t*,int,int);
template void conv1d_tiled_caching<int16_t,512>(const int16_t*,const int16_t*,int16_t*,int,int);
template void conv1d_tiled_caching<int16_t,1024>(const int16_t*,const int16_t*,int16_t*,int,int);
