#include "lomb.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <vector>
#include <stdexcept>
static FILE *capture=nullptr,*progress=nullptr;
static Config config;
static std::vector<State> actual,oracle;
static uint64_t written=0,compared=0;
int64_t observer_ns=0;
static void put(const void* p,size_t n){if(n>2000000000ULL-written||fwrite(p,1,n,capture)!=n)throw std::runtime_error("full capture write/2GB budget failed");written+=n;}
static void get(FILE* f,void* p,size_t n){if(fread(p,1,n,f)!=n)throw std::runtime_error("short prepared oracle");}
State* observe_begin(Config c,const float* x,const float* y,const float* freqs){
  const char* path=getenv("LOMB_CAPTURE");if(!path||!*path)return nullptr;
  config=c;written=compared=0;
  const char* opath=getenv("LOMB_ORACLE");
  if(opath&&*opath){FILE* f=fopen(opath,"rb");if(!f)throw std::runtime_error("source/math oracle open failed");Header h;get(f,&h,sizeof(h));if(h.magic!=0x4c534f31||h.version!=1||h.config.nx!=c.nx||h.config.nf!=c.nf||h.config.y_dot!=c.y_dot){fclose(f);throw std::runtime_error("oracle source configuration differs");}
    std::vector<float> inputs(size_t(c.nx)*2+c.nf);get(f,inputs.data(),inputs.size()*4);
    if(memcmp(inputs.data(),x,size_t(c.nx)*4)||memcmp(inputs.data()+c.nx,y,size_t(c.nx)*4)||memcmp(inputs.data()+2*c.nx,freqs,size_t(c.nf)*4)){fclose(f);throw std::runtime_error("ALL actual inputs differ source/math oracle");}
    oracle.resize(c.nf);get(f,oracle.data(),size_t(c.nf)*sizeof(State));fclose(f);
  }
  capture=fopen(path,"wbx");if(!capture)throw std::runtime_error("LOMB_CAPTURE must be new");
  const char* log=getenv("LOMB_PROGRESS");if(log&&*log){progress=fopen(log,"wx");if(!progress)throw std::runtime_error("LOMB_PROGRESS must be new");}
  actual.resize(c.nf);Header h={0x4c534331,1,c};put(&h,sizeof(h));put(x,size_t(c.nx)*4);put(y,size_t(c.nx)*4);put(freqs,size_t(c.nf)*4);return actual.data();
}
void observe_call(const float* output,unsigned iteration){
  if(!capture)return;
  auto start=std::chrono::steady_clock::now();
  for(unsigned i=0;i<config.nf;++i)if(!std::isfinite(output[i])||memcmp(output+i,&actual[i].value,4))throw std::runtime_error("actual output/state nonfinite or inconsistent");
  if(!oracle.empty()){if(memcmp(actual.data(),oracle.data(),size_t(config.nf)*sizeof(State)))throw std::runtime_error("EVERY actual state differs prepared source/math oracle");compared+=uint64_t(config.nf)*9;}
  put(&iteration,4);put(&work,sizeof(work));put(actual.data(),size_t(config.nf)*sizeof(State));
  if(progress){fprintf(progress,"call=%u/%u ALLfrequencies=%u source_math=%s fields=%llu logical_lanes=%llu actual_sample_pairs=%llu\n",iteration+1,config.repeat,config.nf,oracle.empty()?"NOT_REQUESTED":"PASS",(unsigned long long)compared,(unsigned long long)work.lanes,(unsigned long long)work.pairs);fflush(progress);fflush(capture);}
  observer_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start).count();
}
void observe_end(const float* cpu,bool error){if(!capture)return;uint32_t end=error;put(&end,4);put(cpu,size_t(config.nf)*4);put(&work,sizeof(work));put(&compared,8);FILE* f=capture;capture=nullptr;if(fclose(f))throw std::runtime_error("capture close failed");if(progress){fclose(progress);progress=nullptr;}}
