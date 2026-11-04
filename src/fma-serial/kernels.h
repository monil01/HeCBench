#ifndef FMA_SERIAL_KERNELS_H
#define FMA_SERIAL_KERNELS_H
#include <cstddef>
#include <type_traits>
#include "low_precision.h"
// Original flattened pack/channel mapping, including float4/half8 tails.
// Scalar CPU lanes avoid the original GPU vector reinterpretation aliasing.
template<class T>
static void fma_basic(const T*a,const T*b,T*out,const int*ii,const int*oi,
                      int num_ops,int C,int NA,int NC) {
  constexpr int width=std::is_same_v<T,float>?4:
    (std::is_same_v<T,Half>||std::is_same_v<T,BFloat16>)?8:1;
  int packs=C/width;
  for(size_t index=0;index<size_t(num_ops)*packs;++index) {
    int op=index/packs,pack=index%packs,input=ii[op],output=oi[op];
    if(input<0||input>=NA||output<0||output>=NC)continue;
    for(int lane=0;lane<width;++lane) {
      int ch=pack*width+lane;
      out[size_t(output)*C+ch]+=a[size_t(input)*C+ch]*b[ch];
    }
  }
  if(C%width)for(int op=0;op<num_ops;++op) {
    int input=ii[op],output=oi[op];
    if(input<0||input>=NA||output<0||output>=NC)continue;
    for(int ch=packs*width;ch<C;++ch)
      out[size_t(output)*C+ch]+=a[size_t(input)*C+ch]*b[ch];
  }
}
// Distinct rowwise implementation: one operation followed by all its channels.
template<class T>
static void fma_rowwise(const T*a,const T*b,T*out,const int*ii,const int*oi,
                        int num_ops,int C,int NA,int NC) {
  for(int op=0;op<num_ops;++op) {
    int input=ii[op],output=oi[op];
    if(input<0||input>=NA||output<0||output>=NC)continue;
    for(int ch=0;ch<C;++ch)
      out[size_t(output)*C+ch]+=a[size_t(input)*C+ch]*b[ch];
  }
}
#endif
