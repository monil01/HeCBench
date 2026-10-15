// Owned float specialization of rmsnorm-omp/common.h. See README.md / LICENSE.
#include "common.h"
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
float* make_random_float(size_t N) {
  float* arr=(float*)malloc(N*sizeof(float));
  if(!arr) return nullptr;
  for(size_t i=0;i<N;i++) {
    arr[i]=rand() / (float)RAND_MAX * 2.f - 1.f;
  }
  return arr;
}
bool validate_result(const float* got,const float* reference,const char* name,
                     size_t size,float tolerance) {
  int faults=0;
  for(size_t i=0;i<size;++i) {
    float t_eff=tolerance+fabs(reference[i])*FLT_EPSILON;
    // Original finite-input tolerance unchanged; guard NaN comparison loopholes.
    if(!std::isfinite(reference[i]) || !std::isfinite(got[i]) ||
       fabs(reference[i]-got[i])>t_eff) {
      if(faults<10) printf("Mismatch of %s at %zu: CPU_ref: %f vs serial: %f\n",
        name,i,reference[i],got[i]);
      ++faults;
    }
  }
  return !faults;
}
