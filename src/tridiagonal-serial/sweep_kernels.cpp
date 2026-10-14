/*
 * Copyright 1993-2010 NVIDIA Corporation.  All rights reserved.
 *
 * Please refer to the NVIDIA end user license agreement (EULA) associated
 * with this source code for terms and conditions that govern your use of
 * this software. Any use, reproduction, disclosure, or distribution of
 * this software and related documentation outside the terms of the EULA
 * is strictly prohibited.
 * 
 * Tridiagonal solvers.
 * Device code for sweep solver (one-system-per-thread).
 * 
 * NVIDIA, Nikolai Sakharnykh, 2009
 */


// solves a bunch of tridiagonal linear systems
// much better performance when doing data reordering before
// so that all memory accesses are coalesced
void sweep_small_systems_local_kernel(
    const float* a_d, 
    const float* b_d, 
    const float* c_d, 
    const float* d_d, 
    float* x_d, 
    const int system_size, 
    const int num_systems,
    const bool reorder,
    const size_t szTeams,
    const size_t szThreads)
{
  for (size_t logical = 0; logical < szTeams * szThreads; ++logical) {
    if (logical >= size_t(num_systems)) continue;
    const int i = int(logical);
    int stride = reorder ? num_systems: 1;
    int base_idx = reorder ? i : i * system_size;

    // local memory
    float a[128];

    float c1, c2, c3;
    float f_i, x_prev, x_next;

    // solving next system:  
    // c1 * u_i+1 + c2 * u_i + c3 * u_i-1 = f_i

    c1 = c_d[base_idx];
    c2 = b_d[base_idx];
    f_i = d_d[base_idx];

    a[1] = - c1 / c2;
    x_prev = f_i / c2;

    // forward trace
    int idx = base_idx;
    x_d[base_idx] = x_prev;
    for (int k = 1; k < system_size-1; k++)
    {
      idx += stride;

      c1 = c_d[idx];
      c2 = b_d[idx];
      c3 = a_d[idx];
      f_i = d_d[idx];

      float q = (c3 * a[k] + c2);
      float t = 1 / q; 
      x_next = (f_i - c3 * x_prev) * t;
      x_d[idx] = x_prev = x_next;

      a[k+1] = - c1 * t;
    }

    idx += stride;

    c2 = b_d[idx];
    c3 = a_d[idx];
    f_i = d_d[idx];

    float q = (c3 * a[system_size-1] + c2);
    float t = 1 / q; 
    x_next = (f_i - c3 * x_prev) * t;
    x_d[idx] = x_prev = x_next;

    // backward trace
    for (int k = system_size-2; k >= 0; k--)
    {
      idx -= stride;
      x_next = x_d[idx];
      x_next += x_prev * a[k+1];
      x_d[idx] = x_prev = x_next;
    }
  }
}

inline int getLocalIdx(int i, int k, int num_systems)
{
  return i + num_systems * k;

  // uncomment for uncoalesced mem access
  // return k + system_size * i;
}

void sweep_small_systems_global_kernel(
    const float* a_d, 
    const float* b_d, 
    const float* c_d, 
    const float* d_d, 
    float* x_d,
    float* w_d,
    const int system_size, 
    const int num_systems,
    const bool reorder,
    const size_t szTeams,
    const size_t szThreads)
{
  // need to check for in-bounds because of the thread block size
  for (size_t logical = 0; logical < szTeams * szThreads; ++logical) {
    if (logical >= size_t(num_systems)) continue;
    const int i = int(logical);

    int stride = reorder ? num_systems: 1;
    int base_idx = reorder ? i : i * system_size;

    float c1, c2, c3;
    float f_i, x_prev, x_next;

    // solving next system:  
    // c1 * u_i+1 + c2 * u_i + c3 * u_i-1 = f_i

    c1 = c_d[base_idx];
    c2 = b_d[base_idx];
    f_i = d_d[base_idx];

    w_d[getLocalIdx(i, 1, num_systems)] = - c1 / c2;
    x_prev = f_i / c2;

    // forward trace
    int idx = base_idx;
    x_d[base_idx] = x_prev;
    for (int k = 1; k < system_size-1; k++)
    {
      idx += stride;

      c1 = c_d[idx];
      c2 = b_d[idx];
      c3 = a_d[idx];
      f_i = d_d[idx];

      float q = (c3 * w_d[getLocalIdx(i, k, num_systems)] + c2);
      float t = 1 / q; 
      x_next = (f_i - c3 * x_prev) * t;
      x_d[idx] = x_prev = x_next;

      w_d[getLocalIdx(i, k+1, num_systems)] = - c1 * t;
    }

    idx += stride;

    c2 = b_d[idx];
    c3 = a_d[idx];
    f_i = d_d[idx];

    float q = (c3 * w_d[getLocalIdx(i, system_size-1, num_systems)] + c2);
    float t = 1 / q; 
    x_next = (f_i - c3 * x_prev) * t;
    x_d[idx] = x_prev = x_next;

    // backward trace
    for (int k = system_size-2; k >= 0; k--)
    {
      idx -= stride;
      x_next = x_d[idx];
      x_next += x_prev * w_d[getLocalIdx(i, k+1, num_systems)];
      x_d[idx] = x_prev = x_next;
    }
  }
}

// Source float4 lanes are simulated by ordinary scalar arrays, not SIMD.
void sweep_small_systems_global_vec4_kernel(
    const float* a_d,const float* b_d,const float* c_d,const float* d_d,
    float* x_d,float* w_d,int system_size,int num_systems,bool reorder,
    size_t szTeams,size_t szThreads) {
  for (size_t logical=0; logical<szTeams*szThreads; ++logical) {
    const size_t first=logical*4;
    if (first>=size_t(num_systems)) continue;
    const size_t stride=reorder ? size_t(num_systems) : 4;
    const size_t base=reorder ? first : first*system_size;
    float previous[4]={0.f,0.f,0.f,0.f};
    for (int lane=0; lane<4; ++lane) {
      if (first+lane>=size_t(num_systems)) continue;
      const size_t idx=base+lane,wi=first+lane+num_systems;
      w_d[wi]=-c_d[idx]/b_d[idx];
      previous[lane]=d_d[idx]/b_d[idx];
      x_d[idx]=previous[lane];
    }
    for (int k=1; k<system_size-1; ++k)
      for (int lane=0; lane<4; ++lane) {
        if (first+lane>=size_t(num_systems)) continue;
        const size_t idx=base+size_t(k)*stride+lane;
        const size_t wi=first+lane+size_t(num_systems)*k;
        const float q=a_d[idx]*w_d[wi]+b_d[idx];
        const float t=1.f/q;
        const float next=(d_d[idx]-a_d[idx]*previous[lane])*t;
        x_d[idx]=previous[lane]=next;
        w_d[wi+num_systems]=-c_d[idx]*t;
      }
    for (int lane=0; lane<4; ++lane) {
      if (first+lane>=size_t(num_systems)) continue;
      const size_t idx=base+size_t(system_size-1)*stride+lane;
      const size_t wi=first+lane+size_t(num_systems)*(system_size-1);
      const float q=a_d[idx]*w_d[wi]+b_d[idx],t=1.f/q;
      const float next=(d_d[idx]-a_d[idx]*previous[lane])*t;
      x_d[idx]=previous[lane]=next;
    }
    for (int k=system_size-2; k>=0; --k)
      for (int lane=0; lane<4; ++lane) {
        if (first+lane>=size_t(num_systems)) continue;
        const size_t idx=base+size_t(k)*stride+lane;
        const size_t wi=first+lane+size_t(num_systems)*(k+1);
        float next=x_d[idx];
        next+=previous[lane]*w_d[wi];
        x_d[idx]=previous[lane]=next;
      }
  }
}
// A complete read phase and complete transposed write phase per logical tile.
// Scalar bounds guards define safe partial edge tiles without dropped values.
void transpose(float* out,const float* in,int width,int height,
               size_t teamsX,size_t teams) {
  for (size_t team=0; team<teams; ++team) {
    const size_t bx=team%teamsX,by=team/teamsX;
    float tile[TRANSPOSE_BLOCK_DIM*(TRANSPOSE_BLOCK_DIM+1)];
    for (int ty=0; ty<TRANSPOSE_BLOCK_DIM; ++ty)
      for (int tx=0; tx<TRANSPOSE_BLOCK_DIM; ++tx) {
        const size_t column=bx*BLOCK_DIM+tx,row=by*BLOCK_DIM+ty;
        tile[ty*(BLOCK_DIM+1)+tx]=column<size_t(width) && row<size_t(height) ?
          in[row*width+column] : 0.f;
      }
    for (int ty=0; ty<TRANSPOSE_BLOCK_DIM; ++ty)
      for (int tx=0; tx<TRANSPOSE_BLOCK_DIM; ++tx) {
        const size_t column=by*BLOCK_DIM+tx,row=bx*BLOCK_DIM+ty;
        if (column<size_t(height) && row<size_t(width))
          out[row*height+column]=tile[tx*(BLOCK_DIM+1)+ty];
      }
  }
}
