//
// Program to solve Laplace equation on a regular 3D grid
//

#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <algorithm>
#include <chrono>
#include <cerrno>
#include <climits>
#include <vector>
#include <stdexcept>
#include "capture.h"
#include "kernel.h"
#include "reference.h"

// declaration, forward

void printHelp(void);

// Main program

static int integer(const char* text) {
  char* end;
  errno = 0;
  long value = strtol(text, &end, 10);
  if (errno || !*text || *end || value < 0 || value > INT_MAX)
    throw std::runtime_error("invalid integer argument");
  return int(value);
}

int main(int argc, char **argv) try {

  // check command line inputs

  if(argc != 6) {
    printHelp();
    return 1;
  }

  const int NX = integer(argv[1]);
  const int NY = integer(argv[2]);
  const int NZ = integer(argv[3]);
  const int REPEAT = integer(argv[4]);
  const int verify = integer(argv[5]);

  // NX is a multiple of 32
  if (NX <= 0 || NX % 32 != 0 || NY <= 0 || NZ <= 0 || REPEAT <= 0) return 1;
  if (size_t(NX) > size_t(INT_MAX) / size_t(NY) / size_t(NZ) || verify > 1)
    throw std::runtime_error("grid exceeds source int indexing or invalid verification flag");

  printf("\nGrid dimensions: %d x %d x %d\n", NX, NY, NZ);
  printf("Result verification %s \n", verify ? "enabled" : "disabled");
 
  // allocate memory for arrays

  const size_t grid3D_size = size_t(NX) * NY * NZ;
  const size_t grid3D_bytes = grid3D_size * sizeof(float);

  std::vector<float> storage1(grid3D_size), storage2(grid3D_size), storage3(grid3D_size);
  float *h_u1 = storage1.data();
  float *h_u2 = storage2.data();
  float *h_u3 = storage3.data();
  Capture evidence(NX, NY, NZ, REPEAT, grid3D_size);

  const int pitch = NX;

  // initialise u1
  int i, j, k;
    
  for (k=0; k<NZ; k++) {
    for (j=0; j<NY; j++) {
      for (i=0; i<NX; i++) {
        int ind = i + j*NX + k*NX*NY;
        if (i==0 || i==NX-1 || j==0 || j==NY-1|| k==0 || k==NZ-1)
          h_u2[ind] = h_u1[ind] = 1.0f;           // Dirichlet b.c.'s
        else
          h_u2[ind] = h_u1[ind] = 0.0f;
      }
    }
  }
  memcpy(h_u3, h_u1, grid3D_bytes);

  {
    // Warmup
    laplace3d(NX, NY, NZ, pitch, h_u1, h_u2);
    evidence.field(h_u2);

    // Execute GPU kernel
    auto start = std::chrono::steady_clock::now();

    for (i = 0; i < REPEAT; ++i) {
      laplace3d(NX, NY, NZ, pitch, h_u1, h_u2);
      std::swap(h_u1, h_u2);
    }

    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    printf("Average kernel execution time: %f (s)\n", (time * 1e-9f) / REPEAT);
  }
  // overwrite the h1_u array on the host after exiting the omp target data region
  evidence.field(h_u1);
  evidence.field(h_u2);
  evidence.finish();
  bool ok = true;
  for (size_t p = 0; p < grid3D_size; ++p)
    if (!std::isfinite(h_u1[p]) || !std::isfinite(h_u2[p])) ok = false;

  if (verify) {
    // Reference
    memcpy(h_u2, h_u3, grid3D_bytes);
    for (i = 0; i < REPEAT; ++i) {
      reference(NX, NY, NZ, h_u2, h_u3);
      std::swap(h_u2, h_u3);
    }

    // verify (may take long for large grid sizes)
    float err = 0.f;
    for (k=0; k<NZ; k++) {
      for (j=0; j<NY; j++) {
        for (i=0; i<NX; i++) {
          int ind = i + j*NX + k*NX*NY;
          err += (h_u1[ind]-h_u2[ind])*(h_u1[ind]-h_u2[ind]);
          if (!std::isfinite(h_u2[ind]) || fabsf(h_u1[ind] - h_u2[ind]) > 1e-3f) {
            ok = false;
          }
        }
      }
    }
    printf("\n RMS error = %f \n", sqrtf(err / grid3D_size));
    printf(" %s\n", ok ? "PASS" : "FAIL");
  }

 // Release CPU memory
  return ok ? 0 : 2;
} catch (const std::exception& error) {
  fprintf(stderr, "laplace3d: %s\n", error.what());
  return 1;
}


//Print help screen
void printHelp(void)
{
  printf("Usage:  laplace3d [OPTION]...\n");
  printf("6-point stencil 3D Laplace test \n");
  printf("\n");
  printf("Example: run 100 iterations on a 256x128x128 grid\n");
  printf("./main 256 128 128 100 1\n");

  printf("\n");
  printf("Options:\n");
  printf("Grid width\n");
  printf("Grid height\n");
  printf("Grid depth\n");
  printf("Number of repetitions\n");
  printf("verify the result\n");
}
