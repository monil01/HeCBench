// Copyright (c) 2021, NVIDIA CORPORATION.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <cstdio>
#include <iostream>
#include <iomanip>
#include <cmath>
#include <limits>
#include <ctime>
#include <chrono>
#include <cstdlib>
#include <stdexcept>
#include "jacobi.hpp"

// Original OMP AND CUDA standard. Never reduce for host runtime.
#define N 2048

#define IDX(i, j) ((i) + (j) * N)

void initialize_data (float* f) {
  // Set up simple sinusoidal boundary conditions
  for (int j = 0; j < N; ++j) {
    for (int i = 0; i < N; ++i) {

      if (i == 0 || i == N-1) {
        f[IDX(i,j)] = sinf(j * 2 * M_PI / (N - 1));
      }
      else if (j == 0 || j == N-1) {
        f[IDX(i,j)] = sinf(i * 2 * M_PI / (N - 1));
      }
      else {
        f[IDX(i,j)] = 0.0f;
      }

    }
  }
}

struct Fields {
  float* f=nullptr;float* old=nullptr;
  ~Fields(){free(f);free(old);}
};
int jacobi_main () {
  // Begin wall timing
  auto start_time = std::chrono::steady_clock::now();

  // Reserve space for the scalar field and the "old" copy of the data
  float* f = (float*) aligned_alloc(64, N * N * sizeof(float));
  float* f_old = (float*) aligned_alloc(64, N * N * sizeof(float));
  Fields memory;memory.f=f;memory.old=f_old;
  if(!f||!f_old)throw std::bad_alloc();
  // Initialize error to a large number
  float error = {std::numeric_limits<float>::max()};
  const float tolerance = 1.e-5f;

  // Initialize data (we'll do this on both f and f_old, so that we don't
  // have to worry about the boundary points later)
  initialize_data(f);
  initialize_data(f_old);
  work_updates=work_copies=0;

  // Iterate until we're converged (but set a cap on the maximum number of
  // iterations to avoid any possible hangs)
  const int max_iters = 10000;
  int num_iters = 0;
  capture_begin(f,N,max_iters,tolerance);

{
  auto start = std::chrono::steady_clock::now();

  while (error > tolerance && num_iters < max_iters) {
    // Initialize error to zero (we'll add to it the following step)
    // Perform a Jacobi relaxation step
    error = jacobi_step(f,f_old,N);
    // Optional read-only capture observer never controls iteration/convergence.
    capture_before_copy(f,f_old,error,num_iters);
      
    // Swap the old data and the new data
    // We're doing this explicitly for pedagogical purposes, even though
    // in this specific application a std::swap would have been OK
    jacobi_copy(f,f_old,N);

    // Normalize the L2-norm of the error by the number of data points
    // and then take the square root
    error = sqrtf(error / (N * N));
    capture_error(error,num_iters);

    // Periodically print out the current error
    if (num_iters % 1000 == 0) {
      std::cout << "Error after iteration " << num_iters << " = " << error << std::endl;
    }

    // Increment the iteration count
    ++num_iters;
  }

  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count()-capture_loop_ns;
  std::cout << "Average execution time per iteration: " << (time * 1e-9f) / num_iters << " (s)\n";
}

  // If we took fewer than max_iters steps and the error is below the tolerance,
  // we succeeded. Otherwise, we failed.

  capture_end(f_old,num_iters);
  bool success=converged(error,num_iters,max_iters,tolerance);
  if (success) {
    std::cout << "PASS" << std::endl;
  }
  else {
    std::cout << "FAIL" << std::endl;
  }

  // CLean up memory allocations
  free(f);
  free(f_old);
  memory.f=memory.old=nullptr;
  if(!success)return -1;

  // End wall timing
  auto end_time = std::chrono::steady_clock::now();
  auto total_time = std::chrono::duration_cast<std::chrono::nanoseconds>(end_time - start_time).count();
  double duration = total_time * 1e-9;
  std::cout << "Total elapsed time: " << std::setprecision(4) << duration << " seconds" << std::endl;

  return 0;
}

int main(int argc,char**) {
  if(argc!=1){fprintf(stderr,"Usage: main (original fixed2048 grid, no arguments)\n");return 1;}
  try{return jacobi_main();}
  catch(const std::exception& e){fprintf(stderr,"Jacobi error: %s\n",e.what());return 2;}
}
