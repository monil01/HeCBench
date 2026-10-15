// Adapted from original CUDA reference.h, same P1 modulo32 policy as kernels.
#include "kernels.h"
void ref_nchw(int N,int C,int HxW,const int* X,int* sum,int* sumsq) {
  for(int c=0;c<C;++c) {
    uint32_t m_val=0,v_val=0;
    for(int n=0;n<N;++n)for(int hw=0;hw<HxW;++hw) {
      const int index=(n*C+c)*HxW+hw;
      m_val+=uint32_t(*(X+index));
      v_val+=uint32_t(*(X+index))*uint32_t(*(X+index));
    }
    sum[c]=signed_word(m_val);sumsq[c]=signed_word(v_val);
  }
}
void ref_nhwc(int N,int C,int HxW,const int* X,int* sum,int* sumsq) {
  for(int c=0;c<C;++c) {
    uint32_t m_val=0,v_val=0;
    for(int i=0;i<N*HxW;++i) {
      const int index=i*C+c;
      m_val+=uint32_t(*(X+index));
      v_val+=uint32_t(*(X+index))*uint32_t(*(X+index));
    }
    sum[c]=signed_word(m_val);sumsq[c]=signed_word(v_val);
  }
}
bool check(int size,const int* d,const int* h) {
  for(int i=0;i<size;++i) {
    // Same mathematical abs difference>1 predicate, avoid overflow on bad data.
    int64_t difference=int64_t(d[i])-int64_t(h[i]);
    if(difference>1 || difference < -1)return false;
  }
  return true;
}
