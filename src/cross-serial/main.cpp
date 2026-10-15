#include "cross.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cerrno>
#include <climits>
#include <cstring>
#include <stdexcept>
struct Buffer {
  void *p;
  explicit Buffer(size_t bytes):p(std::malloc(bytes)) { if (!p) throw std::bad_alloc(); }
  ~Buffer(){std::free(p);}
};
static bool positive(const char *s,int *value) {
  errno=0;char *end=nullptr;long v=std::strtol(s,&end,10);
  if (errno || end==s || *end || v<=0 || v>INT_MAX) return false;
  *value=(int)v;return true;
}
static bool arguments(int argc,char **argv,int *n,int *repeat) {
  // Original signed num_elems and signed size_bytes must fit for BOTH types.
  return argc==3 && positive(argv[1],n) && positive(argv[2],repeat) &&
         *n <= INT_MAX/(3*(int)sizeof(double));
}
static void eval(int dtype,int n,int repeat) {
  size_t elems=(size_t)n*3,bytes=elems*scalar_size(dtype);
  Buffer a(bytes),b(bytes),o(bytes),o2(bytes),o3(bytes);
  initialize(dtype,n,a.p,b.p); // source restart123 per type, interleaved draws.
  void *outputs[]={o.p,o2.p,o3.p};
  for (int variant=0;variant<3;++variant) {
    auto start=std::chrono::steady_clock::now();
    for (int i=0;i<repeat;++i) execute(dtype,variant,n,outputs[variant],a.p,b.p);
    auto end=std::chrono::steady_clock::now();
    auto time=std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
    std::printf("Average execution time of cross%d kernel: %f (us)\n",variant+1,(time*1e-3f)/repeat);
    std::printf("dtype=%d family=%d physical_calls=%llu expected=%d\n",dtype,variant+1,
                (unsigned long long)call_count(dtype,variant),repeat);
    if (call_count(dtype,variant)!=(uint64_t)repeat) throw std::runtime_error("physical call count");
    std::fflush(stdout);
  }
  // Original comparisons and tolerance, not the only accuracy gate.
  size_t errors=0;
  for (size_t i=0;i<elems;++i) {
    if (dtype==0) {
      const float *x=(const float*)o.p,*y=(const float*)o2.p,*z=(const float*)o3.p;
      if (std::fabs(x[i]-y[i])>1e-3 || std::fabs(x[i]-z[i])>1e-3) ++errors;
    } else {
      const double *x=(const double*)o.p,*y=(const double*)o2.p,*z=(const double*)o3.p;
      if (std::fabs(x[i]-y[i])>1e-3 || std::fabs(x[i]-z[i])>1e-3) ++errors;
    }
  }
  std::printf("%s\n",errors?"FAIL":"PASS");
  if (errors) throw std::runtime_error("original native comparison failed");
  Buffer reference(bytes);
  source_cpu(dtype,n,reference.p,a.p,b.p);
  for (int variant=0;variant<3;++variant) {
    size_t source_errors=0,nonfinite=0;
    for (size_t i=0;i<elems;++i) {
      long double actual=read_value(outputs[variant],i,dtype),ref=read_value(reference.p,i,dtype);
      if (std::fabs(actual-ref)>1e-3L) ++source_errors;
      if (!std::isfinite(actual)) ++nonfinite;
    }
    bool exact=std::memcmp(outputs[variant],reference.p,bytes)==0;
    std::printf("source dtype=%d family=%d checked=%zu errors=%zu nonfinite=%zu exact=%d\n",dtype,variant+1,elems,source_errors,nonfinite,exact);
    if (source_errors || nonfinite || !exact) throw std::runtime_error("standalone source CPU check");
  }
  const char *capture=std::getenv("CROSS_CAPTURE"),*label=std::getenv("CROSS_LABEL");
  if (!label) label="native";
  record_field(capture,label,dtype,"a",a.p,bytes);
  record_field(capture,label,dtype,"b",b.p,bytes);
  record_field(capture,label,dtype,"o",o.p,bytes);
  record_field(capture,label,dtype,"o2",o2.p,bytes);
  record_field(capture,label,dtype,"o3",o3.p,bytes);
  std::fflush(stdout);
}
int main(int argc,char **argv) {
  int n,repeat;
  if (!arguments(argc,argv,&n,&repeat)) {
    std::fprintf(stderr,"Usage: %s <number of rows in a 2D tensor> <repeat> (positive source-safe integers)\n",argv[0]);
    return 1;
  }
  try {
    std::printf("=========== Data type is FP32 ==========\n");eval(0,n,repeat);
    std::printf("=========== Data type is FP64 ==========\n");eval(1,n,repeat);
    return 0;
  } catch (const std::exception &e) {std::fprintf(stderr,"FAIL: %s\n",e.what());return 2;}
}
