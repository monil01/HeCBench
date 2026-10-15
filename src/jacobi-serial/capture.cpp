#include "jacobi.hpp"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <chrono>
#include <vector>
#include <stdexcept>
static FILE* dump=nullptr;
static int side=0,limit=0;
static float epsilon=0;
static bool terminal=false;
struct ErrorRecord {float sum,error;};
static std::vector<ErrorRecord> records;
int64_t capture_loop_ns=0;
static void put(const void* p,size_t size,size_t n) {
  if(fwrite(p,size,n,dump)!=n)throw std::runtime_error("Jacobi capture write failed");
}
void capture_begin(const float* initial,int n,int cap,float tolerance) {
  const char* path=getenv("JACOBI_DUMP");if(!path||!*path)return;
  dump=fopen(path,"wbx");if(!dump)throw std::runtime_error("JACOBI_DUMP must name a new writable path");
  side=n;limit=cap;epsilon=tolerance;terminal=false;capture_loop_ns=0;
  records.resize(cap);
  uint32_t header[8]={0x4a414331u,uint32_t(n),uint32_t(cap),0,1,4,0,0};
  put(header,4,8);put(&epsilon,4,1);put(initial,4,size_t(n)*n);
}
void capture_before_copy(const float* f,const float* old,float sum,int iteration) {
  if(!dump)return;
  auto start=std::chrono::steady_clock::now();
  records[iteration].sum=sum;
  // Observer-only prediction chooses which fields to WRITE, never changes the
  // source loop/error/copy. Actual source sqrt still executes after the copy.
  float error=sqrtf(sum/(side*side));
  if(!(error>epsilon&&iteration+1<limit)) {
    put(old,4,size_t(side)*side);put(f,4,size_t(side)*side);terminal=true;
  }
  capture_loop_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start).count();
}
void capture_error(float error,int iteration) {
  if(!dump)return;
  auto start=std::chrono::steady_clock::now();records[iteration].error=error;
  capture_loop_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start).count();
}
void capture_end(const float* old,int iterations) {
  if(!dump)return;
  if(!terminal)throw std::runtime_error("missing terminal Jacobi capture");
  put(old,4,size_t(side)*side);put(records.data(),sizeof(ErrorRecord),iterations);
  put(&work_updates,8,1);put(&work_copies,8,1);
  uint32_t header[8]={0x4a414331u,uint32_t(side),uint32_t(limit),uint32_t(iterations),1,4,uint32_t(iterations),0};
  if(fseek(dump,0,SEEK_SET))throw std::runtime_error("capture header seek failed");
  put(header,4,8);
  FILE* f=dump;dump=nullptr;if(fclose(f))throw std::runtime_error("capture close failed");
}
