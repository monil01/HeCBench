#include "common.h"
#include <stdexcept>
void make_random_float(float*arr,size_t N){
    for(size_t i=0;i<N;++i)arr[i]=rand()/(float)RAND_MAX*2.f-1.f;
}
void validate_result(const float*actual,const float*expected,const char*name,size_t N,float tolerance){
    int faults=0;
    for(size_t i=0;i<N;++i){
        float t_eff=tolerance+fabs(expected[i])*FLT_EPSILON;
        if(!std::isfinite(expected[i])||!std::isfinite(actual[i])||fabs(expected[i]-actual[i])>t_eff){
            printf("Mismatch of %s at %zu: CPU_ref: %f vs GPU: %f\n",name,i,expected[i],actual[i]);
            if(++faults>=10)throw std::runtime_error("LayerNorm native validation failed");
        }
    }
    if(faults)throw std::runtime_error("LayerNorm native validation failed");
}
