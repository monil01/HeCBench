// Original OMP channel-outer reductions, serialized; see LICENSE/README P1.
#include "kernels.h"
void channel_sum_nchw(int n,int c_count,int hxw,const int* x,int* sum,int* sumsq) {
  for(int c=0;c<c_count;++c) {
    uint32_t m_val=0,v_val=0;
    for(int batch=0;batch<n;++batch)for(int hw=0;hw<hxw;++hw) {
      int index=(batch*c_count+c)*hxw+hw;
      uint32_t value=uint32_t(x[index]);
      m_val+=value;v_val+=value*value;
    }
    sum[c]=signed_word(m_val);sumsq[c]=signed_word(v_val);
  }
}
void channel_sum_nhwc(int n,int c_count,int hxw,const int* x,int* sum,int* sumsq) {
  for(int c=0;c<c_count;++c) {
    uint32_t m_val=0,v_val=0;
    for(int i=0;i<n*hxw;++i) {
      int index=i*c_count+c;
      uint32_t value=uint32_t(x[index]);
      m_val+=value;v_val+=value*value;
    }
    sum[c]=signed_word(m_val);sumsq[c]=signed_word(v_val);
  }
}
