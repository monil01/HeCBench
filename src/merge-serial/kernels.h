#ifndef MERGE_SERIAL_KERNELS_H
#define MERGE_SERIAL_KERNELS_H
#include <stdint.h>
#include <float.h>
#include <stdio.h>
#include <stdlib.h>

/* POSITIVEINFINITY
 * Returns maximum value of a type
 */
float positiveInfinity(float tmp) {
  return FLT_MAX;
}

double positiveInfinity(double tmp) {
  return DBL_MAX;
}

uint32_t positiveInfinity(uint32_t tmp) {
  return 0xFFFFFFFFUL;
}

uint64_t positiveInfinity(uint64_t tmp) {
  return 0xFFFFFFFFFFFFFFFFUL;
}

template<typename vec_t>
vec_t getPositiveInfinity() {
  vec_t tmp = 0;
  return positiveInfinity(tmp);
}

/* NEGATIVEINFINITY
 * Returns minimum value of a type
 */
float negativeInfinity(float tmp) {
  return FLT_MIN;
}

double negativeInfinity(double tmp) {
  return DBL_MIN;
}

uint32_t negativeInfinity(uint32_t tmp) {
  return 0;
}

uint64_t negativeInfinity(uint64_t tmp) {
  return 0;
}

template<typename vec_t>
vec_t getNegativeInfinity() {
  vec_t tmp = 0;
  return negativeInfinity(tmp);
}

#define MAX(X,Y) (((X) > (Y)) ? (X) : (Y))
#define MIN(X,Y) (((X) < (Y)) ? (X) : (Y))


/* Literal source 32-lane diagonal search, serialized at every barrier. */
template<typename vec_t>
void workloadDiagonals(const int blocks,
  const vec_t *__restrict A, uint32_t A_length,
  const vec_t *__restrict B, uint32_t B_length,
  uint32_t *__restrict diagonal_path_intersections)
{
  if (blocks <= 0 || !A_length || !B_length ||
      (uint64_t)A_length+B_length > INT32_MAX) {
    fprintf(stderr,"Unsupported MergePath dimensions\n"); exit(1);
  }
  const int gridDim_x=blocks;
  for (int blockIdx_x=0;blockIdx_x<blocks;++blockIdx_x) {
    volatile int32_t x_top,y_top,x_bottom,y_bottom,found;
    int32_t oneorzero[32], current_x[32], current_y[32];
    // Source lane0 initialization before first barrier.
    int32_t combinedIndex=(uint64_t)blockIdx_x*((uint64_t)A_length+B_length)/gridDim_x;
    x_top=MIN(combinedIndex,A_length);
    y_top=combinedIndex>A_length?combinedIndex-A_length:0;
    x_bottom=y_top; y_bottom=x_top; found=0;
    while (!found) {
      for (int threadIdx_x=0;threadIdx_x<32;++threadIdx_x) {
        int threadOffset=threadIdx_x-16;
        current_x[threadIdx_x]=x_top-((x_top-x_bottom)>>1)-threadOffset;
        current_y[threadIdx_x]=y_top+((y_bottom-y_top)>>1)+threadOffset;
        int32_t x=current_x[threadIdx_x],y=current_y[threadIdx_x];
        // x==A_length still has a valid A[x-1]. Source >= excluded the
        // exhausted-A intersection (visible for small/tied/disjoint inputs).
        if (x > (int32_t)A_length || y < 0) oneorzero[threadIdx_x]=0;
        else if (y >= (int32_t)B_length || x < 1) oneorzero[threadIdx_x]=1;
        else oneorzero[threadIdx_x]=(A[x-1]<=B[y])?1:0;
      }
      // Barrier: inspect transitions only after ALL32 flags exist.
      for (int threadIdx_x=1;threadIdx_x<32;++threadIdx_x) {
        if (oneorzero[threadIdx_x]!=oneorzero[threadIdx_x-1]) {
          found=1;
          diagonal_path_intersections[blockIdx_x]=current_x[threadIdx_x];
          diagonal_path_intersections[blockIdx_x+gridDim_x+1]=current_y[threadIdx_x];
        }
      }
      // Barrier, then original lane16 search-window adjustment.
      if (oneorzero[31]!=0) {
        x_bottom=current_x[16];y_bottom=current_y[16];
      } else {
        x_top=current_x[16];y_top=current_y[16];
      }
    }
    if (blockIdx_x==0) {
      diagonal_path_intersections[0]=0;
      diagonal_path_intersections[gridDim_x+1]=0;
      diagonal_path_intersections[gridDim_x]=A_length;
      diagonal_path_intersections[gridDim_x+gridDim_x+1]=B_length;
    }
  }
}

/* Original K512 shared windows, 128 logical lanes, four outputs per lane. */
#define K 512
template<typename vec_t, bool timesections, bool countloops>
void mergeSinglePath(const int blocks,const int threads,
    const vec_t *__restrict A,uint32_t A_length,
    const vec_t *__restrict B,uint32_t B_length,
    const uint32_t *__restrict diagonal_path_intersections,
    vec_t *__restrict C,uint32_t C_length)
{
  if (blocks<=0 || threads!=128 || (uint64_t)A_length+B_length!=C_length) {
    fprintf(stderr,"Unsupported MergePath launch/output dimensions\n"); exit(1);
  }
  const int gridDim_x=blocks,blockDim_x=threads;
  for (int blockIdx_x=0;blockIdx_x<blocks;++blockIdx_x) {
    vec_t A_shared[(K+2)<<1];
    vec_t *B_shared=A_shared+K+2;
    volatile uint32_t x_block_top=0,y_block_top=0,x_block_stop=0,y_block_stop=0;
    for (int threadIdx_x=0;threadIdx_x<threads;++threadIdx_x) {
      switch(threadIdx_x) {
        case 0:x_block_top=diagonal_path_intersections[blockIdx_x];
          A_shared[0]=getNegativeInfinity<vec_t>();break;
        case 64:y_block_top=diagonal_path_intersections[blockIdx_x+gridDim_x+1];
          A_shared[K+1]=getPositiveInfinity<vec_t>();break;
        case 32:x_block_stop=diagonal_path_intersections[blockIdx_x+1];
          B_shared[0]=getNegativeInfinity<vec_t>();break;
        case 96:y_block_stop=diagonal_path_intersections[blockIdx_x+gridDim_x+2];
          B_shared[K+1]=getPositiveInfinity<vec_t>();break;
        default:break;
      }
    }
    // Source A--/B-- was before-allocation pointer UB. Equivalent loads below
    // use zero-based sharedX-1, preserving all512 padded global reads per input.
    while (x_block_top<x_block_stop || y_block_top<y_block_stop) {
      const vec_t *Atemp=A+x_block_top,*Btemp=B+y_block_top;
      for (int threadIdx_x=0;threadIdx_x<threads;++threadIdx_x) {
        uint32_t sharedX=threadIdx_x+1;
        A_shared[sharedX]=Atemp[sharedX-1];B_shared[sharedX]=Btemp[sharedX-1];
        sharedX+=blockDim_x;
        A_shared[sharedX]=Atemp[sharedX-1];B_shared[sharedX]=Btemp[sharedX-1];
        sharedX+=blockDim_x;
        A_shared[sharedX]=Atemp[sharedX-1];B_shared[sharedX]=Btemp[sharedX-1];
        sharedX+=blockDim_x;
        A_shared[sharedX]=Atemp[sharedX-1];B_shared[sharedX]=Btemp[sharedX-1];
      }
      // Barrier: each lane sees the complete current shared windows.
      vec_t *Ctemp=C+x_block_top+y_block_top;
      uint32_t next_x=0,next_y=0;
      for (int threadIdx_x=0;threadIdx_x<threads;++threadIdx_x) {
        uint32_t threadIdX4=threadIdx_x+threadIdx_x;
        threadIdX4=threadIdX4+threadIdX4;
        uint32_t threadIdX4p1=threadIdX4+1,threadIdX4p2=threadIdX4p1+1;
        uint32_t threadIdX4p3=threadIdX4p2+1;
        int32_t offset=threadIdX4>>1;
        uint32_t Ax=offset+1;
        vec_t *BSm1=B_shared+threadIdX4p2,*BS=BSm1+1;
        while (true) {
          offset=(offset+1)>>1;
          // ~Ax originally unsigned: explicitly express intended negative
          // offset without 2^32-element pointer arithmetic on a CPU.
          if (A_shared[Ax]>BSm1[-(int32_t)Ax-1]) {
            if (A_shared[Ax-1]<=BS[-(int32_t)Ax-1]) break;
            Ax=Ax>(uint32_t)offset?Ax-offset:1;
          } else {
            // Original dyadic step can leave the finite local diagonal when
            // both windows reach equal maximum padding. Clamp ONLY the
            // next candidate to its legal [1,diagonal+1] source window.
            Ax=MIN(Ax+offset,threadIdX4+1);
          }
        }
        uint32_t Bx=threadIdX4p2-Ax;
        vec_t Ai=A_shared[Ax],Bi=B_shared[Bx],Ci;
        if(Ai>Bi){Ci=Bi;Bx++;Bi=B_shared[Bx];}else{Ci=Ai;Ax++;Ai=A_shared[Ax];}
        Ctemp[threadIdX4]=Ci;
        if(Ai>Bi){Ci=Bi;Bx++;Bi=B_shared[Bx];}else{Ci=Ai;Ax++;Ai=A_shared[Ax];}
        Ctemp[threadIdX4p1]=Ci;
        if(Ai>Bi){Ci=Bi;Bx++;Bi=B_shared[Bx];}else{Ci=Ai;Ax++;Ai=A_shared[Ax];}
        Ctemp[threadIdX4p2]=Ci;
        Ctemp[threadIdX4p3]=Ai>Bi?Bi:Ai;
        if(threadIdx_x==127){next_x=Ax-1;next_y=Bx-1;}
      }
      // Last source barrier: update only after every lane finishes old window.
      x_block_top+=next_x;y_block_top+=next_y;
    }
  }
}
#endif
