/***************************************************************************
 *
 *            (C) Copyright 2007 The Board of Trustees of the
 *                        University of Illinois
 *                         All Rights Reserved
 *
 ***************************************************************************/

/* 
 * C code for creating the Q data structure for fast convolution-based 
 * Hessian multiplication for arbitrary k-space trajectories.
 *
 * Inputs:
 * kx - VECTOR of kx values, same length as ky and kz
 * ky - VECTOR of ky values, same length as kx and kz
 * kz - VECTOR of kz values, same length as kx and ky
 * x  - VECTOR of x values, same length as y and z
 * y  - VECTOR of y values, same length as x and z
 * z  - VECTOR of z values, same length as x and y
 * phi - VECTOR of the Fourier transform of the spatial basis 
 *      function, evaluated at [kx, ky, kz].  Same length as kx, ky, and kz.
 *
 * recommended g++ options:
 *  -O3 -lm -ffast-math -funroll-all-loops
 */

#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <malloc.h>
#include <chrono>
#include <exception>
#include <vector>
#include <stdexcept>
#include "file.h"
#include "computeQ.cpp"

struct HostAllocations {
  std::vector<void*> pointers;
  void keep(void* p) {pointers.push_back(p);}
  ~HostAllocations() {for(void* p:pointers)free(p);}
};

int main (int argc, char *argv[]) try {
  if (argc != 3) {
    printf("Usage: %s <input filename> <output filename>\n", argv[0]);
    return 1;
  }
  
  char* inputFileName = argv[1];
  char* outputFileName = argv[2];

  int numX, numK;		/* Number of X and K values */
  float *kx, *ky, *kz;		/* K trajectory (3D vectors) */
  float *x, *y, *z;		/* X coordinates (3D vectors) */
  float *phiR, *phiI;		/* Phi values (complex) */
  float *phiMag;		/* Magnitude of Phi */
  float *Qr, *Qi;		/* Q signal (complex) */

  struct kValues* kVals;
  HostAllocations allocations;

  /* Read in data */
  inputData(inputFileName,
	    &numK, &numX,
	    &kx, &ky, &kz,
	    &x, &y, &z,
	    &phiR, &phiI);
  for(float* p:{kx,ky,kz,x,y,z,phiR,phiI})allocations.keep(p);

  printf("%d pixels in output; %d samples in trajectory\n", numX, numK);
  fflush(stdout);

  /* Create CPU data structures */
  createDataStructsCPU(numK, numX, &phiMag, &Qr, &Qi);
  for(float* p:{phiMag,Qr,Qi})allocations.keep(p);
  if(!phiMag||!Qr||!Qi)throw std::runtime_error("host workspace allocation failed");

  /* GPU section 1 (precompute PhiMag) */
  int phiMagBlocks = numK / KERNEL_PHI_MAG_THREADS_PER_BLOCK;
  if (numK % KERNEL_PHI_MAG_THREADS_PER_BLOCK)
    phiMagBlocks++;

  {
    auto start = std::chrono::steady_clock::now();

    computePhiMag(numK,phiR,phiI,phiMag);

    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    printf("computePhiMag time: %f s\n", time * 1e-9f);
    fflush(stdout);
  }

  kVals = (struct kValues*)calloc(numK, sizeof (struct kValues));
  allocations.keep(kVals);
  if(!kVals)throw std::runtime_error("K tile allocation failed");
  for (int k = 0; k < numK; k++) {
    kVals[k].Kx = kx[k];
    kVals[k].Ky = ky[k];
    kVals[k].Kz = kz[k];
    kVals[k].PhiMag = phiMag[k];
  }

  /* GPU section 2 */
  kValues ck [KERNEL_Q_K_ELEMS_PER_GRID];

  {
    for (int i = 0; i < numX; i++) {
      Qr[i] = 0.f;
      Qi[i] = 0.f;
    }

    auto start = std::chrono::steady_clock::now();

    computeQ_GPU(numK, numX, x, y, z, kVals, ck, Qr, Qi);

    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    printf("computeQ time: %f s\n", time * 1e-9f);
  }

  outputData(outputFileName, Qr, Qi, numX);

  return 0;
} catch(const std::exception& e) {
  fprintf(stderr,"mriQ error: %s\n",e.what());return 1;
}
