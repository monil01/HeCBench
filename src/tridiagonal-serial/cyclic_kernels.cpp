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
 * Device code for cyclic reduction (CR).
 *
 * Original CUDA kernel: UC Davis, Yao Zhang & John Owens, 2009
 * 
 * NVIDIA, Nikolai Sakharnykh, 2009
 */


#include <stdexcept>
static void cyclic_host(const float* a_d,const float* b_d,const float* c_d,
                        const float* d_d,float* x_d,int n,int systems,
                        int iterations,size_t teams,size_t threads,bool wrapped) {
  int levels=0;
  for (int v=n/2; v>1; v>>=1) ++levels;
  if (n<2 || n>SYSTEM_SIZE || (n&(n-1)) || iterations!=levels ||
      threads<size_t(n/2) || teams<size_t(systems)) throw std::invalid_argument("CR launch shape");
  for (size_t blid=0; blid<teams; ++blid) {
    if (blid>=size_t(systems)) continue;
    float a[SYSTEM_SIZE],b[SYSTEM_SIZE],c[SYSTEM_SIZE],d[SYSTEM_SIZE],x[SYSTEM_SIZE];
    float an[SYSTEM_SIZE],bn[SYSTEM_SIZE],cn[SYSTEM_SIZE],dn[SYSTEM_SIZE],xn[SYSTEM_SIZE];
    const int half=n/2;
    for (size_t thid=0; thid<threads; ++thid) {
      if (thid>=size_t(half)) continue;
      for (int part=0; part<2; ++part) {
        const int i=int(thid)+part*half;
        const size_t k=blid*n+i;
        a[i]=a_d[k]; b[i]=b_d[k]; c[i]=c_d[k]; d[i]=d_d[k];
      }
    }
    int stride=1,active=half;
    for (int j=0; j<iterations; ++j) {
      stride<<=1;
      const int delta=stride/2;
      for (int thid=0; thid<active; ++thid) {
        const int i=stride*thid+stride-1;
        if (!wrapped && i==n-1) {
          const float tmp=a[i]/b[i-delta];
          bn[i]=b[i]-c[i-delta]*tmp;
          dn[i]=d[i]-d[i-delta]*tmp;
          an[i]=-a[i-delta]*tmp; cn[i]=0.f;
        } else {
          const int right=wrapped ? (i+delta)&(n-1) : i+delta;
          const float tmp1=a[i]/b[i-delta],tmp2=c[i]/b[right];
          bn[i]=b[i]-c[i-delta]*tmp1-a[right]*tmp2;
          dn[i]=d[i]-d[i-delta]*tmp1-d[right]*tmp2;
          an[i]=-a[i-delta]*tmp1; cn[i]=-c[right]*tmp2;
        }
      }
      for (int thid=0; thid<active; ++thid) {
        const int i=stride*thid+stride-1;
        a[i]=an[i]; b[i]=bn[i]; c[i]=cn[i]; d[i]=dn[i];
      }
      active>>=1;
    }
    // Source threads0 and1 both execute this identical reduced solve.
    for (int thid=0; thid<2 && thid<half; ++thid) {
      const int addr1=stride-1,addr2=(stride<<1)-1;
      const float determinant=b[addr2]*b[addr1]-c[addr1]*a[addr2];
      x[addr1]=(b[addr2]*d[addr1]-c[addr1]*d[addr2])/determinant;
      x[addr2]=(d[addr2]*b[addr1]-d[addr1]*a[addr2])/determinant;
    }
    active=2;
    for (int j=0; j<iterations; ++j) {
      const int delta=stride/2;
      for (int thid=0; thid<active; ++thid) {
        const int i=stride*thid+delta-1;
        if (i<0 || i>=n) throw std::invalid_argument("CR recovery index");
        if (i==delta-1) xn[i]=(d[i]-c[i]*x[i+delta])/b[i];
        else xn[i]=(d[i]-a[i]*x[i-delta]-c[i]*x[i+delta])/b[i];
      }
      for (int thid=0; thid<active; ++thid) {
        const int i=stride*thid+delta-1;
        if (i<0 || i>=n) throw std::invalid_argument("CR recovery index");
        x[i]=xn[i];
      }
      stride>>=1; active<<=1;
    }
    for (int thid=0; thid<half; ++thid) {
      x_d[blid*n+thid]=x[thid]; x_d[blid*n+thid+half]=x[thid+half];
    }
  }
}
void cyclic_small_systems_kernel(const float* a,const float* b,const float* c,const float* d,
                                float* x,int n,int systems,int iterations,size_t teams,size_t threads) {
  cyclic_host(a,b,c,d,x,n,systems,iterations,teams,threads,false);
}
void cyclic_branch_free_kernel(const float* a,const float* b,const float* c,const float* d,
                               float* x,int n,int systems,int iterations,size_t teams,size_t threads) {
  cyclic_host(a,b,c,d,x,n,systems,iterations,teams,threads,true);
}

