/*
 * Copyright 1993-2010 NVIDIA Corporation.  All rights reserved.
 *
 * Please refer to the NVIDIA end user license agreement (EULA) associated
 * with this source code for terms and conditions that govern your use of
 * this software. Any use, reproduction, disclosure, or distribution of
 * this software and related documentation outside the terms of the EULA
 * is strictly prohibited.
 *
 */

/*
 * Copyright 1993-2010 NVIDIA Corporation.  All rights reserved.
 * 
 * Tridiagonal solvers.
 * Device code for parallel cyclic reduction (PCR).
 *
 * Original CUDA kernels: UC Davis, Yao Zhang & John Owens, 2009
 * 
 * NVIDIA, Nikolai Sakharnykh, 2009
 */


#include <stdexcept>
static void pcr_host(const float* a_d,const float* b_d,const float* c_d,
                     const float* d_d,float* x_d,int n,int systems,
                     int iterations,size_t teams,size_t threads,bool wrapped) {
  int levels=0;
  for (int v=n/2; v>1; v>>=1) ++levels;
  if (n<2 || n>SYSTEM_SIZE || (n&(n-1)) || iterations!=levels ||
      threads<size_t(n) || teams<size_t(systems)) throw std::invalid_argument("PCR launch shape");
  for (size_t blid=0; blid<teams; ++blid) {
    if (blid>=size_t(systems)) continue;
    float a[SYSTEM_SIZE],b[SYSTEM_SIZE],c[SYSTEM_SIZE],d[SYSTEM_SIZE],x[SYSTEM_SIZE];
    float an[SYSTEM_SIZE],bn[SYSTEM_SIZE],cn[SYSTEM_SIZE],dn[SYSTEM_SIZE];
    for (size_t thid=0; thid<threads; ++thid) {
      if (thid>=size_t(n)) continue;
      const size_t k=blid*n+thid;
      a[thid]=a_d[k]; b[thid]=b_d[k]; c[thid]=c_d[k]; d[thid]=d_d[k];
    }
    int delta=1;
    for (int j=0; j<iterations; ++j) {
      // All threads compute from the previous stage BEFORE any writeback.
      for (int i=0; i<n; ++i) {
        if (!wrapped && i<delta) {
          const float tmp2=c[i]/b[i+delta];
          bn[i]=b[i]-a[i+delta]*tmp2;
          dn[i]=d[i]-d[i+delta]*tmp2;
          an[i]=0.f; cn[i]=-c[i+delta]*tmp2;
        } else if (!wrapped && n-i-1<delta) {
          const float tmp=a[i]/b[i-delta];
          bn[i]=b[i]-c[i-delta]*tmp;
          dn[i]=d[i]-d[i-delta]*tmp;
          an[i]=-a[i-delta]*tmp; cn[i]=0.f;
        } else {
          const int left=wrapped ? (i-delta)&(n-1) : i-delta;
          const int right=wrapped ? (i+delta)&(n-1) : i+delta;
          const float tmp1=a[i]/b[left],tmp2=c[i]/b[right];
          bn[i]=b[i]-c[left]*tmp1-a[right]*tmp2;
          dn[i]=d[i]-d[left]*tmp1-d[right]*tmp2;
          an[i]=-a[left]*tmp1; cn[i]=-c[right]*tmp2;
        }
      }
      // Barrier, coefficient commit, barrier.
      for (int i=0; i<n; ++i) { a[i]=an[i]; b[i]=bn[i]; c[i]=cn[i]; d[i]=dn[i]; }
      delta*=2;
    }
    for (int thid=0; thid<delta; ++thid) {
      const int addr1=thid,addr2=thid+delta;
      const float determinant=b[addr2]*b[addr1]-c[addr1]*a[addr2];
      x[addr1]=(b[addr2]*d[addr1]-c[addr1]*d[addr2])/determinant;
      x[addr2]=(d[addr2]*b[addr1]-d[addr1]*a[addr2])/determinant;
    }
    for (int thid=0; thid<n; ++thid) x_d[blid*n+thid]=x[thid];
  }
}
void pcr_small_systems_kernel(const float* a,const float* b,const float* c,const float* d,
                             float* x,int n,int systems,int iterations,size_t teams,size_t threads) {
  pcr_host(a,b,c,d,x,n,systems,iterations,teams,threads,false);
}
void pcr_branch_free_kernel(const float* a,const float* b,const float* c,const float* d,
                            float* x,int n,int systems,int iterations,size_t teams,size_t threads) {
  pcr_host(a,b,c,d,x,n,systems,iterations,teams,threads,true);
}

