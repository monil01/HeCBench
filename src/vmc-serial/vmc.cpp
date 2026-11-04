#include "summary_stats.h"
#include <cstdlib>
#include <cerrno>
#include <climits>
#include "state_io.h"
#include <chrono>
#include <cstdio>
#include <cmath>
#include <cstring>

// Number of threads per block
#define NTHR_PER_BLK 256
// Number of blocks
#define NBLOCK 56*4
// No. of independent samples
#define Npoint NBLOCK*NTHR_PER_BLK
// No. of generations to equilibrate 
#define Neq 100000
// No. of generations per block
#define Ngen_per_block 5000

// Explicitly typed constants so can easily work with both floats and floats
// Random step size
#define DELTA 2.f
#define FOUR  4.f
#define TWO   2.f
#define ONE   1.f
#define HALF  0.5f
#define ZERO  0.f

typedef float FLOAT;


//inline float EXPONENT(float x) {return expf(x);}
//inline double EXPONENT(double x) {return exp(x);}
//inline float SQRT(float x) {return sqrtf(x);}
//inline double SQRT(double x) {return sqrt(x);}

float LCG_random(unsigned int * seed) {
  const unsigned int m = 2147483648;
  const unsigned int a = 26757677;
  const unsigned int c = 1;
  *seed = (a * (*seed) + c) % m;
  return (float) (*seed) / (float) m;
}

void LCG_random_init(unsigned int * seed) {
  const unsigned int m = 2147483648;
  const unsigned int a = 26757677;
  const unsigned int c = 1;
  *seed = (a * (*seed) + c) % m;
}

void compute_distances(const FLOAT x1, const FLOAT y1, const FLOAT z1, 
                       const FLOAT x2, const FLOAT y2, const FLOAT z2,
                       FLOAT& r1, FLOAT& r2, FLOAT& r12) 
{
    r1 = std::sqrt(x1*x1 + y1*y1 + z1*z1);
    r2 = std::sqrt(x2*x2 + y2*y2 + z2*z2);
    FLOAT xx = x1-x2;
    FLOAT yy = y1-y2;
    FLOAT zz = z1-z2;
    r12 = std::sqrt(xx*xx + yy*yy + zz*zz);
}

FLOAT wave_function(const FLOAT x1, const FLOAT y1, const FLOAT z1, const FLOAT x2, const FLOAT y2, const FLOAT z2) 
{
    FLOAT r1, r2, r12;
    compute_distances(x1, y1, z1, x2, y2, z2, r1, r2, r12);
    return (ONE + HALF*r12)*std::exp(-TWO*(r1 + r2));
}


void propagate(const int npoint, const int nstep, FLOAT* X1, FLOAT* Y1, FLOAT* Z1, 
               FLOAT* X2, FLOAT* Y2, FLOAT* Z2, FLOAT* P, FLOAT* stats, unsigned int* states)
{
  for (int i = 0; i < npoint; i++) {
    FLOAT x1 = X1[i];
    FLOAT y1 = Y1[i];
    FLOAT z1 = Z1[i];
    FLOAT x2 = X2[i];
    FLOAT y2 = Y2[i];
    FLOAT z2 = Z2[i];
    FLOAT p = P[i];
    
    for (int step=0; step<nstep; step++) {
      FLOAT x1new = x1 + (LCG_random(states+i)-HALF)*DELTA;
      FLOAT y1new = y1 + (LCG_random(states+i)-HALF)*DELTA;
      FLOAT z1new = z1 + (LCG_random(states+i)-HALF)*DELTA;
      FLOAT x2new = x2 + (LCG_random(states+i)-HALF)*DELTA;
      FLOAT y2new = y2 + (LCG_random(states+i)-HALF)*DELTA;
      FLOAT z2new = z2 + (LCG_random(states+i)-HALF)*DELTA;
      FLOAT pnew = wave_function(x1new, y1new, z1new, x2new, y2new, z2new);

      if (pnew*pnew > p*p*LCG_random(states+i)) {
        stats[3*npoint+i]++; //naccept ++;
        p = pnew;
        x1 = x1new;
        y1 = y1new;
        z1 = z1new;
        x2 = x2new;
        y2 = y2new;
        z2 = z2new;
      }
      
      FLOAT r1, r2, r12;
      compute_distances(x1, y1, z1, x2, y2, z2, r1, r2, r12);
      
      stats[0*npoint+i] += r1;
      stats[1*npoint+i] += r2;
      stats[2*npoint+i] += r12;
    }
    X1[i] = x1;  
    Y1[i] = y1;  
    Z1[i] = z1;  
    X2[i] = x2;  
    Y2[i] = y2;  
    Z2[i] = z2;  
    P[i] = p;
  }
}

// Initialize random number generator
void initran(const int npoint, unsigned int seed, unsigned int* states) {
  for (int i = 0; i < npoint; i++) {
    states[i] = seed ^ i;
    LCG_random_init(&states[i]);
  }
}

void initialize(const int npoint, FLOAT* x1, FLOAT* y1, FLOAT* z1, 
                FLOAT* x2, FLOAT* y2, FLOAT* z2, FLOAT* psi, unsigned int* states) {
  for (int i = 0; i < npoint; i++) {
    x1[i] = (LCG_random(states+i) - HALF)*FOUR;
    y1[i] = (LCG_random(states+i) - HALF)*FOUR;
    z1[i] = (LCG_random(states+i) - HALF)*FOUR;
    x2[i] = (LCG_random(states+i) - HALF)*FOUR;
    y2[i] = (LCG_random(states+i) - HALF)*FOUR;
    z2[i] = (LCG_random(states+i) - HALF)*FOUR;
    psi[i] = wave_function(x1[i], y1[i], z1[i], x2[i], y2[i], z2[i]);
  }
}

// ZERO stats counters on the GPU
void zero_stats(const int npoint, FLOAT* stats) {
  for (int i = 0; i < npoint; i++) {
    stats[0*npoint+i] = ZERO; // r1
    stats[1*npoint+i] = ZERO; // r2
    stats[2*npoint+i] = ZERO; // r12
    stats[3*npoint+i] = ZERO; // accept count
  }
}

void SumWithinBlocks(const int n, const int threads, FLOAT *data, FLOAT* blocksums)
{
  const int teams = n / threads;
  for (int gid = 0; gid < teams; ++gid) {
    FLOAT sdata[512];
    for (int tid = 0; tid < threads; ++tid) {
      FLOAT st = ZERO;
      for (int i = gid * threads + tid; i < n; i += threads * teams)
        st += data[i];
      sdata[tid] = st;
    } // original publication barrier
    for (unsigned int s = 128; s > 0; s >>= 1) {
      for (int tid = 0; tid < threads; ++tid)
        if (tid < (int)s && tid + (int)s < threads)
          sdata[tid] += sdata[tid + s];
    } // each stride is a separate original barrier phase
    blocksums[gid] = sdata[0];
  }
}

#ifndef VMC_NO_MAIN
int main(int argc, char* argv[]) {
  if (argc != 2) {
    printf("Usage: %s <number of blocks to sample>\n", argv[0]);
    return 1;
  }
  if (!argv[1][0]) return 1;
  for (const char *p=argv[1]; *p; ++p)
    if (*p<'0' || *p>'9') { fprintf(stderr,"Invalid positive sample count\n"); return 1; }
  errno=0;
  char *end=nullptr;
  long parsed=strtol(argv[1], &end, 10);
  if (errno || *end || parsed<1 || parsed>INT_MAX) {
    fprintf(stderr,"Invalid positive sample count\n"); return 1;
  }
  const int Nsample = (int)parsed; // original number of sampled blocks
  
  FLOAT *x1 = (FLOAT*) malloc(Npoint * sizeof(FLOAT));
  FLOAT *y1 = (FLOAT*) malloc(Npoint * sizeof(FLOAT));
  FLOAT *z1 = (FLOAT*) malloc(Npoint * sizeof(FLOAT));
  FLOAT *x2 = (FLOAT*) malloc(Npoint * sizeof(FLOAT));
  FLOAT *y2 = (FLOAT*) malloc(Npoint * sizeof(FLOAT));
  FLOAT *z2 = (FLOAT*) malloc(Npoint * sizeof(FLOAT));
  FLOAT *psi = (FLOAT*) malloc(Npoint * sizeof(FLOAT));
  FLOAT *stats = (FLOAT*) malloc(4 * Npoint * sizeof(FLOAT));
  FLOAT *statsum = (FLOAT*) malloc(4 * sizeof(FLOAT));
  FLOAT *blocksums = (FLOAT*) malloc(NBLOCK * sizeof(FLOAT));
  unsigned int *ranstates = (unsigned int*) malloc(Npoint * sizeof(unsigned int));

  if (!x1 || !y1 || !z1 || !x2 || !y2 || !z2 || !psi || !stats ||
      !statsum || !blocksums || !ranstates) {
    fprintf(stderr, "Allocation failed\n");
    free(x1); free(y1); free(z1); free(x2); free(y2); free(z2);
    free(psi); free(stats); free(statsum); free(blocksums); free(ranstates);
    return 1;
  }
  bool evidence_ok=true;
  {
    initran(Npoint, 5551212, ranstates);
  
    initialize(Npoint, x1, y1, z1, x2, y2, z2, psi, ranstates);
  
    zero_stats(Npoint, stats);
      
    evidence_ok = vmc_write_state(-1, Npoint, x1,y1,z1,x2,y2,z2,psi,stats,ranstates,nullptr) && evidence_ok;
    // Equilibrate
    propagate(Npoint, Neq, x1, y1, z1, x2, y2, z2, psi, stats, ranstates);
  
    evidence_ok = vmc_write_state(0, Npoint, x1,y1,z1,x2,y2,z2,psi,stats,ranstates,nullptr) && evidence_ok;
    // Accumulators for averages over blocks --- use doubles
    double r1_tot = ZERO, r2_tot = ZERO, r12_tot = ZERO;
    VmcMoments moments[3];
    double naccept = ZERO;  // Keeps track of propagation efficiency
  
    double time = 0.0;
  
    for (int sample=0; sample<Nsample; sample++) {
      auto start = std::chrono::steady_clock::now();
  
      zero_stats(Npoint, stats);
  
      propagate(Npoint, Ngen_per_block, x1, y1, z1, x2, y2, z2, psi, stats, ranstates);
  
      //sum_stats(Npoint, stats, statsum, blocksums);
      for (int what=0; what<4; what++) {
        SumWithinBlocks(Npoint, NTHR_PER_BLK, stats+what*Npoint, blocksums);
        SumWithinBlocks(NBLOCK, NBLOCK, blocksums, statsum+what);
      }
  
      auto end = std::chrono::steady_clock::now();
      time += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  
      evidence_ok = vmc_write_state(sample+1, Npoint, x1,y1,z1,x2,y2,z2,psi,stats,ranstates,statsum) && evidence_ok;
      struct {FLOAT r1, r2, r12, accept;} s;
      memcpy(&s, statsum, 4 * sizeof(FLOAT));
  
      naccept += s.accept;
      s.r1 /= Ngen_per_block*Npoint;  
      s.r2 /= Ngen_per_block*Npoint;  
      s.r12 /= Ngen_per_block*Npoint;
  
  #ifdef DEBUG
      printf(" block %6d  %.6f  %.6f  %.6f\n", sample, s.r1, s.r2, s.r12);
  #endif
  
      r1_tot += s.r1;
      r2_tot += s.r2;
      r12_tot += s.r12;
      moments[0].add(s.r1);
      moments[1].add(s.r2);
      moments[2].add(s.r12);
    }
  
    r1_tot /= Nsample;
    r2_tot /= Nsample;
    r12_tot /= Nsample; 
    
    const double r1s = moments[0].standard_error();
    const double r2s = moments[1].standard_error();
    const double r12s = moments[2].standard_error();
    if (!std::isfinite(r1_tot) || !std::isfinite(r2_tot) ||
        !std::isfinite(r12_tot) || !std::isfinite(r1s) ||
        !std::isfinite(r2s) || !std::isfinite(r12s) ||
        !std::isfinite(naccept)) {
      std::fprintf(stderr, "Nonfinite VMC summary rejected\n");
      return 1;
    }
    
    printf(" <r1>  = %.6f +- %.6f\n", r1_tot, r1s);
    printf(" <r2>  = %.6f +- %.6f\n", r2_tot, r2s);
    printf(" <r12> = %.6f +- %.6f\n", r12_tot, r12s);
    
    // avoid int overflow
    printf(" acceptance ratio=%.1f%%\n",
      100.0*naccept/double(Npoint)/double(Ngen_per_block)/double(Nsample));
  
    printf("Average execution time of kernels: %f (s)\n", (time * 1e-9f) / Nsample);
  }

  free(x1);
  free(y1);
  free(z1);
  free(x2);
  free(y2);
  free(z2);
  free(psi);
  free(stats);
  free(blocksums);
  free(statsum);
  free(ranstates);
  return evidence_ok ? 0 : 1;
}
#endif
