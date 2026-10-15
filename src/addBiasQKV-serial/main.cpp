/* Copyright (c) 2019-2023, NVIDIA CORPORATION. All rights reserved.
 * Licensed under the Apache License, Version 2.0; see LICENSE. */
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <climits>
#include <cerrno>
#include <cstring>
#include <random>
#include <stdexcept>
#include <new>
#include "kernel.h"
#include "reference.h"
static unsigned allocation=0;
static void* allocate(size_t n) {
  const char* fail=std::getenv("ADDBIAS_FAIL_ALLOC");
  if(fail && ++allocation==std::strtoul(fail,nullptr,10)) throw std::bad_alloc();
  void* p=std::malloc(n); if(!p) throw std::bad_alloc(); return p;
}
struct Buffers {
  void* p[10]={};
  ~Buffers(){for(void* q:p) std::free(q);}
  void* get(int i,size_t n){return p[i]=allocate(n);}
};
static int positive(const char* s) {
  char* end=nullptr; errno=0; long n=std::strtol(s,&end,10);
  if(errno || !*s || *end || n<=0 || n>INT_MAX) throw std::runtime_error("invalid positive argument");
  return int(n);
}
static void write_data(FILE* f,const void* p,size_t n) {
  if(std::fwrite(p,1,n,f)!=n) throw std::runtime_error("capture write failed");
}
int main(int argc,char** argv) {
 try {
  if(argc!=1 && argc!=6) throw std::runtime_error("usage: main [batch seq hidden heads repeat]");
  int b=8,s=1024,h=768,heads=12,repeat=1000;
  if(argc==6){b=positive(argv[1]);s=positive(argv[2]);h=positive(argv[3]);heads=positive(argv[4]);repeat=positive(argv[5]);}
  if(h%heads || (h/heads)%4 || 3LL*heads*(h/heads/4)>1024 ||
     1LL*b*s>INT_MAX/(3LL*h)) throw std::runtime_error("invalid source geometry or index overflow");
  const int m=b*s,size=h/heads,total=m*3*h,bias_size=3*h;
  Buffers mem;
  auto src=static_cast<uint8_t*>(mem.get(0,total));
  auto bias=static_cast<uint16_t*>(mem.get(1,bias_size*sizeof(uint16_t)));
  auto out=static_cast<uint8_t*>(mem.get(2,total));
  auto reference=static_cast<uint8_t*>(mem.get(3,total));
  auto device_src=static_cast<uint8_t*>(mem.get(4,total));
  auto device_out=static_cast<uint8_t*>(mem.get(5,total));
  auto device_bias=static_cast<uint16_t*>(mem.get(6,bias_size*sizeof(uint16_t)));
  auto input_scale=static_cast<float*>(mem.get(7,sizeof(float)));
  auto output_scale=static_cast<float*>(mem.get(8,sizeof(float)));
  const char* capture=std::getenv("ADDBIAS_CAPTURE");
  auto warm=capture?static_cast<uint8_t*>(mem.get(9,total)):nullptr;
  std::mt19937 rng(123); std::uniform_real_distribution<float> dist(-2.0f,2.0f);
  for(int i=0;i<total;++i) src[i]=ref::f32_to_fp8_e4m3(dist(rng),false);
  for(int i=0;i<bias_size;++i) bias[i]=ref::f32_to_bf16(dist(rng));
  std::memcpy(device_src,src,total); std::memcpy(device_bias,bias,bias_size*sizeof(uint16_t));
  const float is=0.5f,os=1.25f;
  std::memcpy(input_scale,&is,sizeof(float));std::memcpy(output_scale,&os,sizeof(float));
  Work work;
  for(int i=0;i<repeat;++i) kernel(device_out,device_src,device_bias,input_scale,output_scale,m,heads,size,work);
  if(warm) std::memcpy(warm,device_out,total);
  std::fprintf(stderr,"Warmup complete actual calls=%llu words=%llu\n",
    (unsigned long long)work.calls,(unsigned long long)work.words);
  std::fflush(stderr);
  const auto start=std::chrono::high_resolution_clock::now();
  for(int i=0;i<repeat;++i) kernel(device_out,device_src,device_bias,input_scale,output_scale,m,heads,size,work);
  const auto end=std::chrono::high_resolution_clock::now();
  const auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
  std::printf("Average execution time of the kernel: %f (us)\n",(ns*1e-3f)/repeat);
  std::memcpy(out,device_out,total);
  addBiasQKV_reference(reference,src,bias,is,os,m,heads,size,h,false);
  int mismatch=0; for(int i=0;i<total;++i) if(out[i]!=reference[i]) ++mismatch;
  std::printf("%s\n",mismatch?"FAIL":"PASS");
  std::fprintf(stderr,"Actual calls=%llu lanes=%llu words=%llu mismatches=%d\n",
     (unsigned long long)work.calls,(unsigned long long)work.lanes,(unsigned long long)work.words,mismatch);
  if(capture){
    FILE* f=std::fopen(capture,"wb");if(!f) throw std::runtime_error("capture open failed");
    try {
      uint64_t header[]={0x514b564249415331ULL,1,uint64_t(b),uint64_t(s),uint64_t(h),uint64_t(heads),uint64_t(repeat),work.calls,work.lanes,work.words};
      write_data(f,header,sizeof(header));write_data(f,&is,sizeof(is));write_data(f,&os,sizeof(os));
      write_data(f,input_scale,sizeof(float));write_data(f,output_scale,sizeof(float));
      write_data(f,src,total);write_data(f,bias,bias_size*2);write_data(f,device_src,total);
      write_data(f,device_bias,bias_size*2);write_data(f,warm,total);write_data(f,device_out,total);
      write_data(f,out,total);write_data(f,reference,total);
    } catch(...){std::fclose(f);throw;}
    if(std::fclose(f)) throw std::runtime_error("capture close failed");
  }
  return mismatch?1:0;
 } catch(const std::exception& e){std::fprintf(stderr,"ERROR: %s\n",e.what());return 1;}
}
