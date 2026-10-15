#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <chrono>
#include <errno.h>
#include <limits.h>
#include "rand_helpers.h"
#include "constants.h"
#include "wallace_kernel.h"
#include "reference.h"
#include "state_io.h"

int main(int argc, char* argv[]) {
  if (argc != 2) {
    printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }
  char *parse_end;
  errno=0;long parsed=strtol(argv[1],&parse_end,10);
  if(errno||parse_end==argv[1]||*parse_end||parsed<1||parsed>INT_MAX){
    fprintf(stderr,"Invalid positive Wallace repeat\n");return 1;
  }
  const int repeat=parsed;
  static_assert(sizeof(float)==4&&sizeof(unsigned)==4,"Original Wallace FP32/uint32 layout required");

  // host buffers
  float *globalPool = (float *) wallace_alloc(4 * WALLACE_TOTAL_POOL_SIZE);
  float *Pool_ref = (float *) wallace_alloc(4 * WALLACE_TOTAL_POOL_SIZE);

  for (unsigned i = 0; i < WALLACE_TOTAL_POOL_SIZE; i++)
  {
    float x = RandN();
    Pool_ref[i] = globalPool[i] = x;
  }

  float* rngChi2Corrections = (float *) wallace_alloc(4 * WALLACE_CHI2_COUNT);
  for (unsigned int i = 0; i < WALLACE_CHI2_COUNT; i++)
  {
    rngChi2Corrections[i] = MakeChi2Scale(WALLACE_TOTAL_POOL_SIZE);
  }
  float* randomNumbers = (float *) wallace_alloc(4 * WALLACE_OUTPUT_SIZE);
  float* randomNumbers_ref = (float *) wallace_alloc(4 * WALLACE_OUTPUT_SIZE);

  float *chi2Corrections = rngChi2Corrections;

  const unsigned seed = 1;
  bool native_ok=true;
  wallace_dump(0,repeat,seed,globalPool,NULL,rngChi2Corrections,NULL,NULL);

  {
    // warmup and quick validation
    for (int i = 0; i < 30; i++) {
      rng_wallace(seed, globalPool, randomNumbers, chi2Corrections);
    }

    for (int i = 0; i < 30; i++) {
      reference(seed, Pool_ref, randomNumbers_ref, rngChi2Corrections, WALLACE_NUM_BLOCKS);
    }


    bool ok = true;
    for (unsigned int n = 0; n < WALLACE_OUTPUT_SIZE; n++) {
      if (!isfinite(randomNumbers_ref[n]) || !isfinite(randomNumbers[n]) ||
          fabsf(randomNumbers_ref[n] - randomNumbers[n]) > 1e-3f) {
        printf("randNumbers mismatch at index %d: %f %f\n", n, randomNumbers_ref[n], randomNumbers[n]);
        ok = false;
        break;
      }
    }
    for (unsigned int n = 0; n < WALLACE_TOTAL_POOL_SIZE; n++) {
      if (!isfinite(Pool_ref[n]) || !isfinite(globalPool[n]) ||
          fabsf(Pool_ref[n] - globalPool[n]) > 1e-3f) {
        printf("Pool mismatch at index %d: %f %f\n", n, Pool_ref[n], globalPool[n]);
        ok = false;
        break;
      }
    }
    printf("%s\n", ok ? "PASS" : "FAIL");
    native_ok=ok;
    wallace_dump(1,repeat,seed,globalPool,randomNumbers,rngChi2Corrections,Pool_ref,randomNumbers_ref);

    auto start = std::chrono::steady_clock::now();

    for (int i = 0; i < repeat; i++) {
      rng_wallace(seed, globalPool, randomNumbers, chi2Corrections);
    }

    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    printf("Average kernel execution time: %f (us)\n", time * 1e-3f / repeat);
  }
  for(unsigned n=0;n<WALLACE_TOTAL_POOL_SIZE;++n)
    if(!isfinite(globalPool[n])||!isfinite(randomNumbers[n]))native_ok=false;
  if(!native_ok)fprintf(stderr,"Wallace finite/native validation failed\n");
  wallace_dump(2,repeat,seed,globalPool,randomNumbers,rngChi2Corrections,NULL,NULL);

  free(rngChi2Corrections);
  free(randomNumbers);
  free(randomNumbers_ref);
  free(globalPool);
  free(Pool_ref);
  return native_ok?0:1;
}
