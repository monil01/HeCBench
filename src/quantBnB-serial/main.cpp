#include "quant.h"
#include <chrono>
#include <cmath>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>
static bool positive(const char *s,uint64_t max,uint64_t *value) {
  if(!*s || *s=='-')return false;
  errno=0;char *end=nullptr;unsigned long long x=std::strtoull(s,&end,10);
  if(errno || end==s || *end || !x || x>max)return false;
  *value=x;return true;
}
static bool arguments(int argc,char **argv,size_t *n,int *repeat) {
  uint64_t count,reps;
  uint64_t maximum=(uint64_t)INT_MAX*256;
  if(maximum>SIZE_MAX/sizeof(float))maximum=SIZE_MAX/sizeof(float);
  if(argc!=3 || !positive(argv[1],maximum,&count) || !positive(argv[2],INT_MAX,&reps))return false;
  *n=(size_t)count;*repeat=(int)reps;return true;
}
int main(int argc,char **argv) {
  size_t n;int repeat;
  if(!arguments(argc,argv,&n,&repeat)){
    std::fprintf(stderr,"Usage: %s <number of elements> <repeat> (positive source-safe integers)\n",argv[0]);return 1;
  }
  try {
    std::vector<float> A(n);
    std::vector<uint8_t> out(n),ref(n);
    float *code=default_code();
    // Exact source order: draw A[i], then CPU ref[i], before the next draw.
    initialize(n,A.data(),ref.data(),code);
    const int block_size=256;
    auto start=std::chrono::steady_clock::now();
    for(int i=0;i<repeat;++i)quantize_kernel(n,A.data(),out.data(),code);
    auto end=std::chrono::steady_clock::now();
    auto time=std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
    std::printf("Average execution time of kQuantize kernel with block size %d: %f (us)\n",block_size,(time*1e-3f)/repeat);
    bool exact=std::memcmp(out.data(),ref.data(),n)==0;
    std::printf("%s\n",exact?"PASS":"FAIL");
    size_t errors=0,nonfinite=0;
    for(size_t i=0;i<n;++i){if(out[i]!=ref[i])++errors;if(!std::isfinite(A[i]))++nonfinite;}
    std::printf("n=%zu physical_calls=%llu expected=%d source_errors=%zu input_nonfinite=%zu\n",n,(unsigned long long)physical_calls(),repeat,errors,nonfinite);
    if(!exact || physical_calls()!=(uint64_t)repeat || nonfinite)return 2;
    const char *capture=std::getenv("QUANT_CAPTURE"),*label=std::getenv("QUANT_LABEL");if(!label)label="native";
    record_field(capture,label,"A",A.data(),n*sizeof(float));
    record_field(capture,label,"out",out.data(),n);
    record_field(capture,label,"ref",ref.data(),n);
    record_field(capture,label,"code",code,256*sizeof(float));
    return 0;
  }catch(const std::exception &e){std::fprintf(stderr,"FAIL: %s\n",e.what());return 2;}
}
