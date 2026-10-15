// Scalar translation of original bsearch-cuda kernel_BS1..4 and OMP arithmetic.
// No generic library search, changed tie/guard rule, new template framework.
#include "kernels.h"
#include <cstdio>
#include <cstdlib>
#include <limits>
static void guard(const void *a,const void *z,size_t *r,size_t count,size_t n) {
  if(!a||!n||n>(std::numeric_limits<size_t>::max()>>1)||(count&&(!z||!r))) {
    std::fprintf(stderr,"Invalid BSEARCH launch\n");std::exit(1);
  }
}
template <typename T>
void kernel_BS(const T *acc_a,const T *acc_z,size_t *acc_r,size_t zSize,size_t n) {
  guard(acc_a,acc_z,acc_r,zSize,n);
  for(size_t i=0;i<zSize;++i) {
    T z=acc_z[i];size_t low=0,high=n;
    while(high-low>1) {
      size_t mid=low+(high-low)/2;
      if(z<acc_a[mid])high=mid;else low=mid;
    }
    acc_r[i]=low;
  }
}
template <typename T>
void kernel_BS2(const T *acc_a,const T *acc_z,size_t *acc_r,size_t zSize,size_t n) {
  guard(acc_a,acc_z,acc_r,zSize,n);
  for(size_t i=0;i<zSize;++i) {
    unsigned nbits=0;while(n>>nbits)nbits++;
    size_t k=1ULL<<(nbits-1);T z=acc_z[i];
    size_t idx=(acc_a[k]<=z)?k:0;
    while(k>>=1) {
      size_t r=idx|k;
      if(r<n && z>=acc_a[r])idx=r;
    }
    acc_r[i]=idx;
  }
}
template <typename T>
void kernel_BS3(const T *acc_a,const T *acc_z,size_t *acc_r,size_t zSize,size_t n) {
  guard(acc_a,acc_z,acc_r,zSize,n);
  for(size_t i=0;i<zSize;++i) {
    unsigned nbits=0;while(n>>nbits)nbits++;
    size_t k=1ULL<<(nbits-1);T z=acc_z[i];
    size_t idx=(acc_a[k]<=z)?k:0;
    while(k>>=1) {
      size_t r=idx|k;size_t w=r<n?r:n;
      if(z>=acc_a[w])idx=r;
    }
    acc_r[i]=idx;
  }
}
template <typename T>
void kernel_BS4(const T *acc_a,const T *acc_z,size_t *acc_r,size_t zSize,size_t n) {
  guard(acc_a,acc_z,acc_r,zSize,n);
  for(size_t team=0;team<(zSize+255)/256;++team) {
    // Source lane0 writes shared k, then every logical lane observes it.
    unsigned nbits=0;while(n>>nbits)nbits++;
    size_t k=1ULL<<(nbits-1);
    for(size_t lid=0;lid<256;++lid) {
      size_t gid=team*256+lid;if(gid>=zSize)continue;
      size_t p=k;T z=acc_z[gid];
      size_t idx=(acc_a[p]<=z)?p:0;
      while(p>>=1) {
        size_t r=idx|p;size_t w=r<n?r:n;
        if(z>=acc_a[w])idx=r;
      }
      acc_r[gid]=idx;
    }
  }
}
template void kernel_BS<float>(const float*,const float*,size_t*,size_t,size_t);
template void kernel_BS2<float>(const float*,const float*,size_t*,size_t,size_t);
template void kernel_BS3<float>(const float*,const float*,size_t*,size_t,size_t);
template void kernel_BS4<float>(const float*,const float*,size_t*,size_t,size_t);
template void kernel_BS<double>(const double*,const double*,size_t*,size_t,size_t);
template void kernel_BS2<double>(const double*,const double*,size_t*,size_t,size_t);
template void kernel_BS3<double>(const double*,const double*,size_t*,size_t,size_t);
template void kernel_BS4<double>(const double*,const double*,size_t*,size_t,size_t);
