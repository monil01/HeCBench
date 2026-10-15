// Direct CUDA team/lane translation. Original row grouping and arithmetic kept.
#include "kernel.h"
#include <cmath>
#include <cstdint>

double romberg_f(double x){return std::exp(x)*std::sin(x);}
static unsigned int getFirstSetBitPos(int n){return std::log2(static_cast<float>(n&-n))+1;}
void romberg(double a0,double b0,double*result,int nwg,int wgs){
  for(int block=0;block<nwg;++block){
    double smem[17*64];
    double diff=(b0-a0)/nwg;
    double b=a0+(block+1)*diff,a=a0+block*diff;
    const int max_eval=1<<16;
    double step=(b-a)/max_eval;
    for(int lane=0;lane<wgs;++lane){
      double local_col[17];
      for(int i=0;i<17;++i)local_col[i]=0.0;
      int k;
      if(!lane){k=wgs;local_col[0]=romberg_f(a)+romberg_f(b);}else k=lane;
      for(;k<max_eval;k+=wgs)local_col[17-getFirstSetBitPos(k)]+=2.0*romberg_f(a+step*k);
      for(int i=0;i<17;++i)smem[17*lane+i]=local_col[i];
    }
    // Each column has a distinct owner; publish all 17 before lane zero reads.
    for(int lane=0;lane<17;++lane){
      double sum=0;
      for(int i=lane;i<wgs*17;i+=17)sum+=smem[i];
      smem[lane]=sum;
    }
    double table[17];table[0]=smem[0];
    for(int k=1;k<17;++k)table[k]=table[k-1]+smem[k];
    for(int k=0;k<17;++k)table[k]*=(b-a)/(1<<(k+1));
    for(int col=0;col<16;++col)
      for(int row=16;row>col;--row)
        table[row]=table[row]+(table[row]-table[row-1])/((std::int64_t(1)<<(2*col+1))-1);
    result[block]=table[16];
  }
}
