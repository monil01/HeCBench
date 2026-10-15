// TEST ONLY, never production-linked. Execute the actual original complete
// OMP driver sequentially (pragmas ignored, no OpenMP flag/runtime). Observer
// substitutions only inspect allocation/final fields and each source RMS.
#include <cstdio>
#include <iostream>
#include <iomanip>
#include <cmath>
#include <limits>
#include <ctime>
#include <chrono>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include <stdexcept>
#include <omp.h>
static void* reference_alloc(size_t,size_t);
static void reference_free(void*);
static float reference_sqrtf(float);
#define aligned_alloc reference_alloc
#define free reference_free
#define sqrtf reference_sqrtf
#define main original_source_main
#include "../jacobi-omp/main.cpp"
#undef main
#undef sqrtf
#undef free
#undef aligned_alloc
#undef IDX
#undef N
static float* source_buffers[2]={};
static unsigned allocated=0,released=0,steps=0;
static int expected_steps=0;
static const float *expected_new=nullptr,*expected_old=nullptr,*expected_previous=nullptr,*expected_sums=nullptr,*expected_errors=nullptr;
static std::vector<float> previous;
static uint64_t comparisons=0;
static void equal(float actual,float expected,const char* reason) {
  ++comparisons;if(memcmp(&actual,&expected,4))throw std::runtime_error(reason);
}
static void* reference_alloc(size_t alignment,size_t bytes) {
  if(allocated>=2||bytes!=size_t(2048)*2048*4)throw std::runtime_error("original source allocation shape differs");
  void* p=aligned_alloc(alignment,bytes);if(!p)throw std::bad_alloc();
  source_buffers[allocated++]=static_cast<float*>(p);return p;
}
static void reference_free(void* pointer) {
  if(released>=2||pointer!=source_buffers[released])throw std::runtime_error("original source cleanup order differs");
  auto* f=static_cast<float*>(pointer);const float* expected=released==0?expected_new:expected_old;
  for(size_t i=0;i<size_t(2048)*2048;++i)equal(f[i],expected[i],"full actual field differs from complete original CPU source");
  std::free(pointer);source_buffers[released++]=nullptr;
}
static float reference_sqrtf(float value) {
  if(steps>=unsigned(expected_steps))throw std::runtime_error("original source takes more physical iterations");
  float result=std::sqrt(value);
  equal(value,expected_sums[steps]/(2048*2048),"original source FP32 reduction trajectory differs");
  equal(result,expected_errors[steps],"original source normalized FP32 error trajectory differs");
  if(steps+1==unsigned(expected_steps)) {
    for(size_t i=0;i<previous.size();++i)equal(previous[i],expected_previous[i],"actual previous field differs from complete original CPU source");
  }else memcpy(previous.data(),source_buffers[0],previous.size()*4);
  ++steps;return result;
}
void full_original_compare(const float* initial,const float* old_previous,const float* result,const float* old_final,const float* sums,const float* errors,int count) {
  allocated=released=steps=0;comparisons=0;expected_steps=count;
  expected_new=result;expected_old=old_final;expected_previous=old_previous;
  expected_sums=sums;expected_errors=errors;
  previous.resize(size_t(2048)*2048);initialize_data(previous.data());
  for(size_t i=0;i<previous.size();++i)equal(initial[i],previous[i],"actual initial field differs from literal original initialization");
  try {
    int status=original_source_main();
    if(status!=0||steps!=unsigned(count)||released!=2)throw std::runtime_error("complete original CPU driver convergence/failure differs");
  }catch(...){for(float*& p:source_buffers){std::free(p);p=nullptr;}throw;}
  printf("COMPLETE ORIGINAL CPU SOURCE PASS steps=%u exact_field_and_trace_comparisons=%llu; observer time is not benchmark timing\n",steps,(unsigned long long)comparisons);
}
