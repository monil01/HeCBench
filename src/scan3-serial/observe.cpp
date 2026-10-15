#include "scan.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <vector>
#include <stdexcept>
static FILE* capture=nullptr;
static FILE* progress=nullptr;
static const float* expected=nullptr;
static std::vector<float> previous;
static unsigned length,repeat;
static uint64_t compared=0,written=0;
int64_t observer_ns=0;
static void put(const void* p,size_t bytes){if(bytes>2000000000ULL-written||fwrite(p,1,bytes,capture)!=bytes)throw std::runtime_error("capture write/2GB limit failed");written+=bytes;}
void observe_begin(const float* input,const float* source,unsigned n,unsigned r){
  const char* path=getenv("SCAN3_CAPTURE");if(!path||!*path)return;
  capture=fopen(path,"wbx");if(!capture)throw std::runtime_error("SCAN3_CAPTURE must be new");
  const char* log=getenv("SCAN3_PROGRESS");if(log&&*log){progress=fopen(log,"wx");if(!progress)throw std::runtime_error("SCAN3_PROGRESS must be new");}
  expected=source;length=n;repeat=r;previous.resize(n);written=compared=0;
  uint32_t h[4]={0x53434e33,1,n,r};put(h,sizeof(h));put(input,size_t(n)*4);put(source,size_t(n)*4);
}
void observe_call(const float* actual,unsigned family,unsigned iteration){
  if(!capture)return;
  auto start=std::chrono::steady_clock::now();
  bool first=family==0;bool changed=first||memcmp(actual,previous.data(),size_t(length)*4)!=0;
  uint32_t rec[4]={family,iteration,changed?length:0,0};put(rec,sizeof(rec));put(&work,sizeof(work));
  if(changed){put(actual,size_t(length)*4);memcpy(previous.data(),actual,size_t(length)*4);}
  // Compare EVERY actual output, not a sample/hash. Never feeds production.
  if(memcmp(actual,expected,size_t(length)*4))throw std::runtime_error("actual full scan differs canonical source FP32");
  compared+=length;
  if(progress&&(family==0||iteration==0||(iteration+1)%100==0||iteration+1==repeat)){
    fprintf(progress,"family=%u iteration=%u/%u all_outputs=%u source=PASS compared=%llu additions=%llu cub_allocs=%llu cub_frees=%llu\n",family,iteration+1,repeat,length,(unsigned long long)compared,(unsigned long long)work.additions,(unsigned long long)work.cub_allocs,(unsigned long long)work.cub_frees);fflush(progress);fflush(capture);
  }
  observer_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start).count();
}
void observe_end(bool a,bool b){if(!capture)return;uint32_t end[4]={3,unsigned(a),unsigned(b),0};put(end,sizeof(end));put(&work,sizeof(work));put(&compared,8);FILE* f=capture;capture=nullptr;if(fclose(f))throw std::runtime_error("capture close failed");if(progress){fclose(progress);progress=nullptr;}}
