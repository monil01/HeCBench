#ifndef VMC_SOURCE_CPU_H
#define VMC_SOURCE_CPU_H
// Literal original OpenMP arithmetic and RNG; only pragmas removed.
// Independent state, never calls production propagator or distance helpers.
namespace source_cpu {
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


}
#endif
