// Direct serial form of the checked-in lud-omp/CUDA 16x16 kernels.
#include "lud.h"
#include <cmath>
#include <cstddef>
#include <stdexcept>

static void pivot(float x) {
  if(x==0 || !std::isfinite(x)) throw std::runtime_error("Zero/nonfinite unpivoted LU pivot");
}
void lud_diagonal(float *m,int n,int off) {
  float shadow[256];
  // All16 column lanes load before the first source barrier.
  for(int tx=0;tx<16;++tx)
    for(int row=0;row<16;++row) shadow[row*16+tx]=m[(off+row)*(size_t)n+off+tx];
  for(int i=0;i<15;++i) {
    pivot(shadow[i*16+i]);
    for(int tx=i+1;tx<16;++tx) {
      for(int j=0;j<i;++j)
        shadow[tx*16+i]-=shadow[tx*16+j]*shadow[j*16+i];
      shadow[tx*16+i]/=shadow[i*16+i];
    } // source lower-column barrier
    for(int tx=i+1;tx<16;++tx)
      for(int j=0;j<i+1;++j)
        shadow[(i+1)*16+tx]-=shadow[(i+1)*16+j]*shadow[j*16+tx];
    // source upper-row barrier
  }
  for(int tx=0;tx<16;++tx)
    for(int row=1;row<16;++row) m[(off+row)*(size_t)n+off+tx]=shadow[row*16+tx];
}
void lud_perimeter(float *m,int n,int off) {
  int count=(n-off)/16-1;
  for(int bx=0;bx<count;++bx) {
    float dia[256],row[256],col[256];
    // All32 logical lanes participate: split diagonal halves as source.
    for(int tx=0;tx<32;++tx) {
      int idx=tx%16;
      if(tx<16) {
        for(int i=0;i<8;++i) dia[i*16+idx]=m[(off+i)*(size_t)n+off+idx];
        for(int i=0;i<16;++i) row[i*16+idx]=m[(off+i)*(size_t)n+off+(bx+1)*16+idx];
      } else {
        for(int i=8;i<16;++i) dia[i*16+idx]=m[(off+i)*(size_t)n+off+idx];
        for(int i=0;i<16;++i) col[i*16+idx]=m[(off+(bx+1)*16+i)*(size_t)n+off+idx];
      }
    } // source load barrier
    for(int tx=0;tx<32;++tx) {
      int idx=tx%16;
      if(tx<16) {
        for(int i=1;i<16;++i)
          for(int j=0;j<i;++j) row[i*16+idx]-=dia[i*16+j]*row[j*16+idx];
      } else {
        for(int i=0;i<16;++i) {
          for(int j=0;j<i;++j) col[idx*16+i]-=col[idx*16+j]*dia[j*16+i];
          pivot(dia[i*16+i]);
          col[idx*16+i]/=dia[i*16+i];
        }
      }
    } // source solve barrier
    for(int tx=0;tx<32;++tx) {
      int idx=tx%16;
      if(tx<16) {
        for(int i=1;i<16;++i) m[(off+i)*(size_t)n+off+(bx+1)*16+idx]=row[i*16+idx];
      } else {
        for(int i=0;i<16;++i) m[(off+(bx+1)*16+i)*(size_t)n+off+idx]=col[i*16+idx];
      }
    }
  }
}
void lud_internal(float *m,int n,int off) {
  int count=(n-off)/16-1;
  for(int team=0;team<count*count;++team) {
    int bx=team%count,by=team/count;
    int gr=off+(by+1)*16,gc=off+(bx+1)*16;
    float row[256],col[256];
    for(int lane=0;lane<256;++lane) {
      int tx=lane%16,ty=lane/16;
      row[ty*16+tx]=m[(off+ty)*(size_t)n+gc+tx];
      col[ty*16+tx]=m[(gr+ty)*(size_t)n+off+tx];
    } // source load barrier
    for(int lane=0;lane<256;++lane) {
      int tx=lane%16,ty=lane/16;
      float sum=0;
      for(int i=0;i<16;++i) sum+=col[ty*16+i]*row[i*16+tx];
      m[(gr+ty)*(size_t)n+gc+tx]-=sum;
    }
  }
}
void lud_serial(float *m,int n) {
  if(!m || n<16 || n%16) throw std::runtime_error("Matrix dimension must be a positive multiple of16");
  for(int off=0;off<n;off+=16) {
    lud_diagonal(m,n,off);
    if(off+16<n) { lud_perimeter(m,n,off); lud_internal(m,n,off); }
  }
}
