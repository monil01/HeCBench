// Scalar form of the original OMP/CUDA C=A+scalar*B kernel.
// Original UT-Battelle notice is retained in LICENSE.
#include "kernel.h"
#include <cstdlib>
#include <cstdio>
void triad_kernel(const float* A,const float* B,float* C,float scalar,int offset,int elemsInBlock){
  if(!A||!B||!C||offset<0||elemsInBlock<=0){std::fprintf(stderr,"Invalid Triad kernel geometry\n");std::exit(1);}
  for (int gid = 0; gid < elemsInBlock; gid++)
    C[offset+gid] = A[offset+gid] + scalar*B[offset+gid];
}
