#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <memory>
#include "kernel.h"
#include "audit.h"

template <int vec_size,typename scalar_t>
static bool test_threads_copy(size_t n,int repeat) {
  std::unique_ptr<scalar_t[]> in_h(new scalar_t[n]),out_h(new scalar_t[n]);
  std::unique_ptr<scalar_t[]> in_d(new scalar_t[n]),out_d(new scalar_t[n]);
  std::unique_ptr<scalar_t[]> ref(new scalar_t[n]);
  audit_begin(n,sizeof(scalar_t),vec_size,repeat);
  for(size_t i=0;i<n;++i) {
    int draw=std::rand();
    in_h[i]=static_cast<float>(draw)/static_cast<float>(RAND_MAX);
    audit_draw(draw,in_h.get()+i,i);
  }
  std::memcpy(in_d.get(),in_h.get(),n*sizeof(scalar_t));
  source_cpu_copy(in_h.get(),ref.get(),n,sizeof(scalar_t));
  audit_inputs(in_h.get(),in_d.get(),ref.get());
  reset_kernel_calls();
  for(int i=0;i<100;++i)
    threads_copy_kernel<scalar_t,vec_size>(in_d.get(),out_d.get(),n);
  std::memcpy(out_h.get(),out_d.get(),n*sizeof(scalar_t));
  int status=std::memcmp(out_h.get(),in_h.get(),n*sizeof(scalar_t));
  std::cout<<(status?"FAIL":"PASS")<<std::endl;
  audit_stage(in_h.get(),in_d.get(),out_d.get(),out_h.get(),ref.get(),0);
  auto start=std::chrono::steady_clock::now();
  for(int i=0;i<repeat;++i)
    threads_copy_kernel_base<scalar_t>(in_d.get(),out_d.get(),n);
  auto end=std::chrono::steady_clock::now();
  auto time=std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
  float avg_time_ms=time*1e-6/repeat;
  float total_GBytes=2*n*sizeof(scalar_t)/1000.0/1000.0;
  std::cout<<"Average base kernel execution time (ms):"<<avg_time_ms<<" Throughput:"
           <<total_GBytes/avg_time_ms<<" GB/s"<<std::endl;
  std::memcpy(out_h.get(),out_d.get(),n*sizeof(scalar_t));
  audit_stage(in_h.get(),in_d.get(),out_d.get(),out_h.get(),ref.get(),1);
  start=std::chrono::steady_clock::now();
  for(int i=0;i<repeat;++i)
    threads_copy_kernel<scalar_t,vec_size>(in_d.get(),out_d.get(),n);
  end=std::chrono::steady_clock::now();
  time=std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
  avg_time_ms=time*1e-6/repeat;
  std::cout<<"Average kernel execution time (ms):"<<avg_time_ms<<" Throughput:"
           <<total_GBytes/avg_time_ms<<" GB/s"<<std::endl;
  std::memcpy(out_h.get(),out_d.get(),n*sizeof(scalar_t));
  audit_stage(in_h.get(),in_d.get(),out_d.get(),out_h.get(),ref.get(),2);
  return status==0;
}
static bool parse(const char *s,size_t low,size_t high,size_t &v) {
  if(!s || !*s)return false;
  for(const char *p=s;*p;++p)if(*p<'0'||*p>'9')return false;
  errno=0;char *end=nullptr;unsigned long long x=std::strtoull(s,&end,10);
  if(errno || *end || x<low || x>high)return false;
  v=size_t(x);return true;
}
#define CASE(V,T,M) std::cout<<#T #V ": ";ok=test_threads_copy<V,T>(numel*M,int(repeat))&&ok
int main(int argc,char **argv) {
  size_t repeat=0,numel=size_t(1024)*1024*256+2;
  if((argc!=2 && argc!=3) || !parse(argv[1],1,INT_MAX,repeat) ||
     (argc==3 && !parse(argv[2],1,(SIZE_MAX-4096)/16,numel))) {
    std::cerr<<"Usage: "<<argv[0]<<" <repeat> [elements]"<<std::endl;return 1;
  }
  try {
    audit_initialize();
    std::cout<<"1GB threads copy test ..."<<std::endl;
    std::srand(19937);
    bool ok=true;
    CASE(1,int,1);CASE(2,int,1);CASE(4,int,1);CASE(8,int,1);CASE(16,int,1);
    CASE(1,short,2);CASE(2,short,2);CASE(4,short,2);CASE(8,short,2);CASE(16,short,2);
    CASE(1,char,4);CASE(2,char,4);CASE(4,char,4);CASE(8,char,4);CASE(16,char,4);
    return ok?0:2;
  }catch(const std::exception &e){std::cerr<<"threadcpy: "<<e.what()<<std::endl;return 1;}
}
