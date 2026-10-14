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
 * Host code for sweep solver (one-system-per-thread).
 *
 * NVIDIA, Nikolai Sakharnykh, 2009
 */

#ifndef _SWEEP_SMALL_SYSTEMS_
#define _SWEEP_SMALL_SYSTEMS_

#include <algorithm>   // std::swap
#include <new>
#include "tridiagonal.h"
#include "sweep_kernels.cpp"


const char *sweepKernelNames[] = { 
  "sweep_small_systems_local_kernel",      // use local memory for temp array
  "sweep_small_systems_global_kernel",    // use global memory for temp array
  "sweep_small_systems_global_vec4_kernel",  // use global memory abd solve 4 systems per thread
  "transpose",              // data reordering
};  

double runReorderKernel(float* d_a, float* d_t, int width, int height)
{
  // set transpose kernel execution parameters
  size_t szTeamX = shrRoundUp(TRANSPOSE_BLOCK_DIM, width) / TRANSPOSE_BLOCK_DIM;
  size_t szTeamY = shrRoundUp(TRANSPOSE_BLOCK_DIM, height) / TRANSPOSE_BLOCK_DIM;
  size_t szTeam = szTeamX * szTeamY;

  transpose(d_t, d_a, width, height, szTeamX, szTeam);

  // run computations on GPUs in parallel
  double sum_time = 0.0;
  shrDeltaT(0);
  for (int iCycles = 0; iCycles < BENCH_ITERATIONS; iCycles++)
  {
    transpose(d_t, d_a, width, height, szTeamX, szTeam);
  }

  sum_time = shrDeltaT(0);
  double time = sum_time / BENCH_ITERATIONS;

  return time;
}

double runSweepKernel(
    float* a, 
    float* b, 
    float* c, 
    float* d, 
    float* x, 
    float* t, 
    float* w, 
    int system_size, 
    int num_systems,
    bool reorder)
{
  size_t szTeam;
  size_t szThreads;

  // set main kernel execution parameters
  if (useVec4) szThreads = SWEEP_BLOCK_SIZE / 4;
  else szThreads = SWEEP_BLOCK_SIZE;
  szTeam = shrRoundUp(SWEEP_BLOCK_SIZE, num_systems) / szThreads;

  if (useLmem) 
    sweep_small_systems_local_kernel(
      a, b, c, d, x, system_size, num_systems, reorder, szTeam, szThreads);
  else if (useVec4) 
    sweep_small_systems_global_vec4_kernel(
      a, b, c, d, x, w, system_size, num_systems, reorder, szTeam, szThreads);
  else 
    sweep_small_systems_global_kernel(
      a, b, c, d, x, w, system_size, num_systems, reorder, szTeam, szThreads);

  shrLog("  looping %i times..\n", BENCH_ITERATIONS);  

  // run computations on GPUs in parallel
  double sum_time = 0.0;
  shrDeltaT(0);
  for (int iCycles = 0; iCycles < BENCH_ITERATIONS; iCycles++)
  {
    if (useLmem) 
      sweep_small_systems_local_kernel(
        a, b, c, d, x, system_size, num_systems, reorder, szTeam, szThreads);
    else if (useVec4) 
      sweep_small_systems_global_vec4_kernel(
        a, b, c, d, x, w, system_size, num_systems, reorder, szTeam, szThreads);
    else 
      sweep_small_systems_global_kernel(
        a, b, c, d, x, w, system_size, num_systems, reorder, szTeam, szThreads);
  }
  sum_time = shrDeltaT(0);
  double time = sum_time / BENCH_ITERATIONS;

  return time;
}

double sweep_small_systems(float *a, float *b, float *c, float *d, float *x, 
    int system_size, int num_systems, bool reorder = false)
{
  if (reorder) shrLog("sweep_data_reorder_kernel\n"); 
  if (useLmem) shrLog("%s\n", sweepKernelNames[0]); 
  else if (useVec4) shrLog("%s\n", sweepKernelNames[2]); 
  else shrLog("%s\n", sweepKernelNames[1]); 

  const unsigned int mem_size = num_systems * system_size;

  // CUDA source copies all coefficients to independent device arrays. Keep
  // that ownership: pointer swaps must not overwrite caller coefficients.
  float* ad=(float*)malloc(mem_size*sizeof(float));
  float* bd=(float*)malloc(mem_size*sizeof(float));
  float* cd=(float*)malloc(mem_size*sizeof(float));
  float* dd=(float*)malloc(mem_size*sizeof(float));
  float* xd=(float*)malloc(mem_size*sizeof(float));
  float* t=(float*)malloc(mem_size*sizeof(float));
  float* w=(float*)malloc(mem_size*sizeof(float));
  if (!ad || !bd || !cd || !dd || !xd || !t || !w) {
    free(ad); free(bd); free(cd); free(dd); free(xd); free(t); free(w);
    throw std::bad_alloc();
  }
  memcpy(ad,a,mem_size*sizeof(float)); memcpy(bd,b,mem_size*sizeof(float));
  memcpy(cd,c,mem_size*sizeof(float)); memcpy(dd,d,mem_size*sizeof(float));

  int workSize = num_systems;

  double reorder_time = 0.0;
  double solver_time = 0.0;

{
  if (reorder)
  {
    // transpose input data
    reorder_time += runReorderKernel(ad, t, system_size, workSize);
    std::swap(ad, t);

    reorder_time += runReorderKernel(bd, t, system_size, workSize);
    std::swap(bd, t);

    reorder_time += runReorderKernel(cd, t, system_size, workSize);
    std::swap(cd, t);

    reorder_time += runReorderKernel(dd, t, system_size, workSize);
    std::swap(dd, t);
  }

  // run solver
  solver_time = runSweepKernel(ad, bd, cd, dd, xd, t, w, system_size, workSize, reorder);

  if (reorder)
  {
    // transpose result back
    reorder_time += runReorderKernel(xd, t, workSize, system_size);
    std::swap(xd, t);
  } 
}
  
  memcpy(x,xd,mem_size*sizeof(float));
  free(ad); free(bd); free(cd); free(dd); free(xd); free(t);
  free(w);
  return solver_time + reorder_time;
}

#endif
