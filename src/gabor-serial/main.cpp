#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cerrno>
#include <climits>
#include <new>
#include <stdexcept>
#include "kernel.h"
#include "reference.h"
#include "capture.h"

struct Buffer {
  double* data;
  explicit Buffer(double* p):data(p) {if(!p) throw std::bad_alloc();}
  ~Buffer() {std::free(data);}
  double* release() {double* p=data;data=nullptr;return p;}
};

static int positive(const char* text) {
  errno=0;char* end;long value=std::strtol(text,&end,10);
  if(errno||!*text||*end||value<=0||value>INT_MAX) throw std::runtime_error("invalid positive integer");
  return int(value);
}

static double* generateGaborKernelSerial(int repeat,unsigned int height,unsigned int width,
                                        unsigned int par_T,double par_L,double theta,Capture& evidence) {
  Parameters p=parameters(height,width,par_T,par_L,theta);
  Buffer field(static_cast<double*>(std::malloc(size_t(height)*width*sizeof(double))));
  int64_t elapsed=0;
  auto start=std::chrono::steady_clock::now();
  for(int i=0;i<repeat;++i) {
    gabor_step(height,width,p,field.data);
    if(i==0 && evidence.enabled()) {
      auto first_end=std::chrono::steady_clock::now();
      elapsed+=std::chrono::duration_cast<std::chrono::nanoseconds>(first_end-start).count();
      // No extra warmup. Snapshot the FIRST of the original physical calls.
      // Evidence-mode segmentation excludes I/O; remaining repeat-1 still run.
      evidence.first(field.data);
      start=std::chrono::steady_clock::now();
    }
  }
  auto end=std::chrono::steady_clock::now();
  elapsed+=std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
  std::printf("Average kernel execution time: %f (us)\n",(elapsed*1e-3f)/repeat);
  evidence.final(field.data);
  return field.release();
}

int main(int argc,char** argv) try {
  if(argc!=4) {std::printf("Usage: %s <height> <width> <repeat>\n",argv[0]);return 1;}
  int height=positive(argv[1]),width=positive(argv[2]),repeat=positive(argv[3]);
  if(uint64_t(height)*uint64_t(width)>uint64_t(INT_MAX)) throw std::runtime_error("source signed indexing range exceeded");
  if(uint64_t(height)*uint64_t(width)>SIZE_MAX/sizeof(double)) throw std::runtime_error("source byte size overflow");
  const unsigned int par_T=13;
  const double par_L=2.65;
  const double theta=45;
  Capture evidence(height,width,repeat);
  Buffer host(generateGaborKernelHost(height,width,par_T,par_L,theta));
  evidence.reference(host.data);
  Buffer actual(generateGaborKernelSerial(repeat,height,width,par_T,par_L,theta,evidence));
  bool ok=true;
  for(int i=0;i<height*width;++i)
    if(!std::isfinite(host.data[i])||!std::isfinite(actual.data[i])||std::fabs(host.data[i]-actual.data[i])>1e-3) ok=false;
  std::printf("%s\n",ok?"PASS":"FAIL");return ok?0:2;
} catch(const std::exception& e) {std::fprintf(stderr,"gabor: %s\n",e.what());return 1;}
