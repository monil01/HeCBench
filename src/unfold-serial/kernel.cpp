#include "unfold.h"
static uint64_t count=0;
uint64_t unfold_calls(){return count;}
static void fold_one(int64_t i,int *grad_out,const int *grad_in,int64_t idx_dim,int64_t size,int64_t step,int64_t grad_in_dim_stride,int64_t grad_in_last_dim_stride,int64_t grad_in_dim_size) {
    int *grad_out_data = grad_out + i;
    const int *grad_in_data = grad_in + i;

    int64_t left_fold_idx = (idx_dim > size) ? (idx_dim - size) / step : 0;
    if (!(left_fold_idx * step <= idx_dim &&
          idx_dim < left_fold_idx * step + size)) {
      left_fold_idx++;
    }

    int64_t right_fold_idx = idx_dim / step;
    if (right_fold_idx >= grad_in_dim_size) {
      right_fold_idx = grad_in_dim_size - 1;
    }

    for (int64_t fold_idx = left_fold_idx; fold_idx <= right_fold_idx;
         fold_idx++) {
      const int64_t idx_last_dim = idx_dim - fold_idx * step;
      *grad_out_data +=
          grad_in_data[fold_idx * grad_in_dim_stride +
                       idx_last_dim * grad_in_last_dim_stride];
    }
}

void unfold_backward_internal(int *out,const int *in,int64_t idx_dim,int64_t size,int64_t step,int64_t stride,int64_t last_stride,int64_t n) {
 ++count;
 const int grid=(int(n)+255)/256;
 for(int bid=0;bid<grid;bid++)for(int tid=0;tid<64;tid++){
  int idx=bid*256+tid;
  for(int slot=0;slot<4;slot++){
   if(idx<n){fold_one(idx,out,in,idx_dim,size,step,stride,last_stride,n);idx+=64;}
  }
 }
}
