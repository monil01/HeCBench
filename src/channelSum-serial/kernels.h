#ifndef CHANNEL_SUM_KERNELS_H
#define CHANNEL_SUM_KERNELS_H
#include <cstdint>
#include <climits>
static_assert(sizeof(int)==4 && CHAR_BIT==8,"source words require int32");
inline int signed_word(uint32_t x) {
  return x<=INT_MAX ? int(x) : int(int64_t(x)-INT64_C(4294967296));
}
void channel_sum_nchw(int,int,int,const int*,int*,int*);
void channel_sum_nhwc(int,int,int,const int*,int*,int*);
void ref_nchw(int,int,int,const int*,int*,int*);
void ref_nhwc(int,int,int,const int*,int*,int*);
bool check(int,const int*,const int*);
#endif
