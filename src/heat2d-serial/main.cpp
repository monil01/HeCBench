#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <assert.h>
#include <math.h>
#include <chrono>
#include <utility>
#include <vector>
#include <cerrno>
#include <climits>
#include <stdexcept>
#include "state_io.h"
// Source stencil bodies unchanged. Defined sparse background / strict CLI P1.

#define NTX 16
#define NTY 16

void usage(char *argv[]) {
  fprintf(stderr, " Usage: %s LX LY NITER\n", argv[0]);
  return;
}

void reference(float *out, const float *in, const float delta, const float norm, const int Lx, const int Ly)
{
  for (int y = 0; y < Ly; y++) {
    for (int x = 0; x < Lx; x++) {
      int v00 = y*Lx + x;
      int v0p = y*Lx + (x + 1)%Lx;
      int v0m = y*Lx + (Lx + x - 1)%Lx;
      int vp0 = ((y+1)%Ly)*Lx + x;
      int vm0 = ((Ly+y-1)%Ly)*Lx + x;
      out[v00] = norm*in[v00] + delta*(in[v0p] + in[v0m] + in[vp0] + in[vm0]);
    }
  }
}

void dev_lapl_iter(float *out, const float *in, const float delta, const float norm, const int Lx, const int Ly)
{
  for (int y = 0; y < Ly; y++) {
    for (int x = 0; x < Lx; x++) {
      int v00 = y*Lx + x;
      int v0p = y*Lx + (x + 1)%Lx;
      int v0m = y*Lx + (Lx + x - 1)%Lx;
      int vp0 = ((y+1)%Ly)*Lx + x;
      int vm0 = ((Ly+y-1)%Ly)*Lx + x;
      out[v00] = norm*in[v00] + delta*(in[v0p] + in[v0m] + in[vp0] + in[vm0]);
    }
  }
}

#ifndef HEAT2D_NO_MAIN
static int positive(const char*s){char*end;errno=0;long v=strtol(s,&end,10);
  if(errno||end==s||*end||v<1||v>INT_MAX)throw std::invalid_argument("Expected positive integer");
  return v;}
int main(int argc, char *argv[]) try {
  /* Check the number of command line arguments */
  if(argc != 4) {
    usage(argv);
    exit(1);
  }
  /* The length of the array in x and y is read from the command
     line */
  int Lx = positive(argv[1]);
  int Ly = positive(argv[2]);
  if (Lx % NTX != 0 ||  Ly % NTY != 0) {
    printf("Array length LX and LY must be a multiple of block size %d and %d, respectively\n",
          NTX, NTY);
    exit(1);
  }
  /* The number of iterations */
  int niter = positive(argv[3]);
  if(Lx>INT_MAX/Ly)throw std::invalid_argument("Grid exceeds original int index range");
  const size_t count=size_t(Lx)*Ly;

  /* Fixed "sigma" */
  const float sigma = 0.01;
  const float xdelta = sigma / (1.0+4.0*sigma);
  const float xnorm = 1.0/(1.0+4.0*sigma);

  printf(" Ly,Lx = %d,%d\n", Ly, Lx);
  printf(" niter = %d\n", niter);

  /* Allocate the buffer for the data */
  srand(123);
  // P1: original unselected malloc cells indeterminate. Define zero background.
  std::vector<float> buffer_storage(count,0.f),h_out_storage(count),h_in_storage(count);
  float *buffer=buffer_storage.data(),*h_out=h_out_storage.data(),*h_in=h_in_storage.data();
  std::vector<int> draws;draws.reserve(Lx/16+Ly/16);

  int i, j, x, y;
  for (i = 0; i < Lx; i += 16) {
    int draw=rand();draws.push_back(draw);x=draw % Lx;
    for (j = 0; j < Ly; j++)
       buffer[x + j*Lx] = 1.f;
  }
  for (i = 0; i < Ly; i += 16) {
    int draw=rand();draws.push_back(draw);y=draw % Ly;
    for (j = 0; j < Lx; j++)
       buffer[j + y*Lx] = 1.f;
  }
  memcpy(h_in, buffer, sizeof(float)*Lx*Ly);
  heat2d_dump(0,Lx,Ly,niter,xdelta,xnorm,draws,buffer,nullptr,nullptr,nullptr,nullptr);

  for(i=0; i<niter; i++) {
    reference (h_out, h_in, xdelta, xnorm, Lx, Ly);
    std::swap(h_out, h_in);
  }

  std::vector<float> d_out_storage(count),d_in_storage(count);
  float *d_out=d_out_storage.data(),*d_in=d_in_storage.data();
  memcpy(d_in, buffer, sizeof(float)*Lx*Ly);

  double t0;
  /* Fixed number of threads per block (in x- and y-direction), number
     of blocks per direction determined by dimensions Lx, Ly */
  {
    auto start = std::chrono::steady_clock::now();
    for(i=0; i<niter; i++) {
      dev_lapl_iter(d_out, d_in, xdelta, xnorm, Lx, Ly);
      std::swap(d_out, d_in);
    }
    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    t0 = time * 1e-3 / niter;
  }

  heat2d_dump(1,Lx,Ly,niter,xdelta,xnorm,draws,buffer,h_in,h_out,d_in,d_out);

  printf("Serial: iters = %8d, (Lx,Ly) = %6d, %6d, t = %8.1f usec/iter, BW = %6.3f GB/s, P = %6.3f Gflop/s\n",
  	 niter, Lx, Ly, t0,
  	 Lx*Ly*sizeof(float)*2.0/(t0*1.0e3),
  	 (Lx*Ly*6.0)/(t0*1.0e3));

  // verification
  bool ok = true;
  for (i = 0; i < Lx*Ly; i++) {
    // choose 1e-2 because the error rate increases with the iteration from 1 to 100000
    if ( !std::isfinite(h_in[i]) || !std::isfinite(d_in[i]) || fabs(h_in[i] - d_in[i]) > 1e-2 ) {
      printf("Mismatch at %d cpu=%f gpu=%f\n", i, h_in[i], d_in[i]);
      ok = false;
      break;
    }
  }
  printf("%s\n", ok ? "PASS" : "FAIL");

  return ok?0:1;
}catch(const std::exception&e){fprintf(stderr,"Heat2D error: %s\n",e.what());return 1;}
#endif
