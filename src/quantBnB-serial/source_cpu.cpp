#include "quant.h"
#include <cmath>
#include <random>
// Literal host/device source dQuantize body, distinct owned CPU helper/TU.
// No call into production; same existing template retained, only0 activated.
namespace source_reference {
template <int STOCHASTIC>
uint8_t
dQuantize(float* smem_code, const float rand, float x)
{
    int pivot = 127;
    int upper_pivot = 255;
    int lower_pivot = 0;

    float lower = -1.0f;
    float upper = 1.0f;

    float val = smem_code[pivot];
    for(int i = 64; i > 0; i>>=1)
    {
        if(x > val)
        {
            lower_pivot = pivot;
            lower = val;
            pivot+=i;
        }
        else
        {
            upper_pivot = pivot;
            upper = val;
            pivot-=i;
        }
        val = smem_code[pivot];
    }

    if(upper_pivot == 255)
        upper = smem_code[upper_pivot];
    if(lower_pivot == 0)
        lower = smem_code[lower_pivot];

    if(!STOCHASTIC)
    {
      if(x > val)
      {
        float midpoint = (upper+val)*0.5f;
        if(x > midpoint)
        {
          return upper_pivot;
        }
        else
          return pivot;
      }
      else
      {
        float midpoint = (lower+val)*0.5f;
        if(x < midpoint)
          return lower_pivot;
        else
          return pivot;
      }
    }
    else
    {
      if(x > val)
      {
        float dist_to_upper = fabsf(upper-x);
        float dist_full = upper-val;
        if(rand >= dist_to_upper/dist_full) return upper_pivot;
        else return pivot;
      }
      else
      {
        float dist_to_lower = fabsf(lower-x);
        float dist_full = val-lower;
        if(rand >= dist_to_lower/dist_full) return lower_pivot;
        else return pivot;
      }
    }
}


}

uint8_t source_cpu(float *table,float x){return source_reference::dQuantize<0>(table,0.f,x);}
void initialize(size_t n,float *A,uint8_t *ref,float *table) {
  std::mt19937 gen{19937};
  std::normal_distribution<float> d{0.f,1.f};
  for(size_t i=0;i<n;++i) {
    A[i]=d(gen);
    ref[i]=source_cpu(table,A[i]);
  }
}
