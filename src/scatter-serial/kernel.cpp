#include "kernel.h"
// Original kernel body; explicit canonical block/lane scheduling, no atomics.
template <typename scalar_t, ReductionType REDUCE>
void scatter_kernel(const scalar_t *src_data,
                    const TensorInfo<int64_t, int64_t> index_info,
                    scalar_t *out_data, int E, int K, int N, int numel) {
  const int grids = (numel + 255) / 256;
  for (int block = 0; block < grids; ++block) {
    for (int lane = 0; lane < 256; ++lane) {
      int thread_idx = block * 256 + lane;
      int b = thread_idx / (E * K);
      int k = thread_idx % K;
      if (thread_idx < numel) {
        int64_t offset = IndexToOffset<int64_t, int64_t, -1>::get(thread_idx, index_info);
        int64_t idx = index_info.data[offset];
        Reducer<scalar_t, REDUCE>::atomic_write(out_data + b * N * K + idx * K + k,
                                               src_data[thread_idx]);
      }
    }
  }
}
#define INSTANTIATE(T,R) template void scatter_kernel<T,R>(const T*, const TensorInfo<int64_t,int64_t>, T*, int,int,int,int);
#define TYPE(T) INSTANTIATE(T,MUL) INSTANTIATE(T,DIV) INSTANTIATE(T,SUM) INSTANTIATE(T,MIN) INSTANTIATE(T,MAX)
TYPE(int32_t) TYPE(int64_t) TYPE(float) TYPE(double)
#undef TYPE
#undef INSTANTIATE
