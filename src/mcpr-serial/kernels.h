#ifndef MCPR_KERNELS_H
#define MCPR_KERNELS_H
// Scalar source operations; explicit original logical blocks and lanes.
void compute_probs(
  const double* __restrict alphas,
  const double* __restrict rands,
        double* __restrict probs,
  int n, int K, int M,
  int threads, int blocks, double* raw_counts = nullptr)
{
  for (int block = 0; block < blocks; ++block)
  for (int lane = 0; lane < threads; ++lane) {
    int i = block * threads + lane;
    if (i >= n) continue;
    double maxval;    
    int m, k;
    int maxind;
    double M_d = (double) M; 
    double w[21]; // w[K]

    for(k = 0; k < K; ++k){   // initialize probs (though already done on CPU)
      probs[i*K + k] = 0.0;
    }

    // core computations
    for(m = 0; m < M; ++m){   // loop over Monte Carlo iterations
      for(k = 0; k < K; ++k){  // generate W ~ N(alpha, 1)
        w[k] = alphas[i*K + k] + rands[m*K + k];
      }

      // determine which category has max W
      maxind = K-1;
      maxval = w[K-1];
      for(k = 0; k < (K-1); ++k){
        if(w[k] > maxval){
          maxind = k;
          maxval = w[k];
        } 
      }
      probs[i*K + maxind] += 1.0;
    }

    // compute final proportions
    for(k = 0; k < K; ++k) {
      if (raw_counts) raw_counts[i*K + k] = probs[i*K + k];
      probs[i*K + k] /= M_d;
    }
  }
}

void compute_probs_unitStrides(
  const double* __restrict alphas,
  const double* __restrict rands,
        double* __restrict probs,
  int n, int K, int M,
  int threads, int blocks, double* raw_counts = nullptr)
{
  for (int block = 0; block < blocks; ++block)
  for (int lane = 0; lane < threads; ++lane) {
    int i = block * threads + lane;
    if (i >= n) continue;
    double maxval;    
    int m, k;
    int maxind;
    double M_d = (double) M; 
    double w[21]; // w[K]

    for(k = 0; k < K; ++k){  // initialize probs (though already done on CPU)
      probs[k*n + i] = 0.0;
    }

    // core computations
    for(m = 0; m < M; ++m){    // loop over Monte Carlo iterations
      for(k = 0; k < K; ++k){  // generate W ~ N(alpha, 1)
        // with +i we now have unit strides in inner loop
        w[k] = alphas[k*n + i] + rands[k*M + m];
      }

      // determine which category has max W
      maxind = K-1;
      maxval = w[K-1];
      for(k = 0; k < (K-1); ++k){
        if(w[k] > maxval){
          maxind = k;
          maxval = w[k];
        } 
      }
      probs[maxind*n + i] += 1.0;
    }

    // compute final proportions
    for(k = 0; k < K; ++k) {
      // unit strides
      if (raw_counts) raw_counts[k*n + i] = probs[k*n + i];
      probs[k*n + i] /= M_d;
    }
  }
}

void compute_probs_unitStrides_sharedMem(
  const double* __restrict alphas,
  const double* __restrict rands,
        double* __restrict probs,
  int n, int K, int M,
  int threads, int blocks, double* raw_counts = nullptr)
{
  for (int block = 0; block < blocks; ++block) {
    double shared[21 * 96 * 2];  // Original disjoint per-lane storage.
    for (int threadIdx_x = 0; threadIdx_x < threads; ++threadIdx_x) {
      int threads_per_block = threads;
      int i = block * threads + threadIdx_x;
      if (i < n) {

        // set up shared memory: half for probs and half for w
        double* probs_shared = shared;

        // shared mem is one big block, so need to index into latter portion of it to use for w
        double* w = &shared[K*threads_per_block];

        double maxval;    
        int m, k;
        int maxind;
        double M_d = (double) M; 

        // initialize shared memory probs
        for(k = 0; k < K; ++k) {
          probs_shared[k*threads_per_block + threadIdx_x] = 0.0;
        }

        // core computation
        for(m = 0; m < M; ++m){     // loop over Monte Carlo iterations 
          for(k = 0; k < K; ++k){   // generate W ~ N(alpha, 1)
            w[k*threads_per_block + threadIdx_x] = alphas[k*n + i] + rands[k*M + m];
          }
          maxind = K-1;
          maxval = w[(K-1)*threads_per_block + threadIdx_x];
          for(k = 0; k < (K-1); ++k){
            if(w[k*threads_per_block + threadIdx_x] > maxval){
              maxind = k;
              maxval = w[k*threads_per_block + threadIdx_x];
            } 
          }
          probs_shared[maxind*threads_per_block + threadIdx_x] += 1.0;
        }

        for(k = 0; k < K; ++k) {
          if (raw_counts) raw_counts[k*n + i] = probs_shared[k*threads_per_block + threadIdx_x];
          probs_shared[k*threads_per_block + threadIdx_x] /= M_d;
        }

        // copy to device memory so can be returned to CPU
        for(k = 0; k < K; ++k) {
          probs[k*n + i] = probs_shared[k*threads_per_block + threadIdx_x];
        }
      }
    }
  }
}

#endif
