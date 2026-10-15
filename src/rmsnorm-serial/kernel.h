#ifndef RMSNORM_KERNEL_H
#define RMSNORM_KERNEL_H
#include <cstdint>
void rmsnorm_forward_kernel(const float*,const float*,float*,int64_t,int64_t,float,int);
void rmsnorm_forward_kernel2(const float*,const float*,float*,int64_t,int64_t,float,int);
#endif
