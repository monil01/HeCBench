/*
 * Copyright 2010 by NVIDIA Corporation. All rights reserved. All
 * information contained herein is proprietary and confidential to NVIDIA
 * Corporation. Any use, reproduction, or disclosure without the written
 * permission of NVIDIA Corporation is prohibited.
 */
#include "capture.h"
#include <chrono>
#include <cstdlib>
#include <cerrno>
// The original three host templates retain per-slot copy-in/out and timers.
#define TEST_BODY(OP, ID, LABEL) \
  U64 before=bits(*h);std::memcpy(d,h,sizeof(T));U64 copied=read_word(d); \
  auto start=std::chrono::steady_clock::now(); \
  for(int r=0;r<repeat;++r) atomic##OP##Derived(d,NUM_BLOCKS,BLOCK_SIZE); \
  auto end=std::chrono::steady_clock::now(); \
  auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count(); \
  std::printf("Atomic " LABEL " for data type %s | Average execution time: %f (s)\n",name,(ns*1e-9f)/repeat); \
  std::memcpy(h,d,sizeof(T)); \
  if(!write_phase(cap,type_id(h),ID,repeat,before,copied,read_word(d),bits(*h)))io=false; \
  std::fflush(stdout)
template<typename T>void testMin(T*h,T*d,int repeat,const char*name,FILE*cap,bool&io){TEST_BODY(Min,0,"min");}
template<typename T>void testMax(T*h,T*d,int repeat,const char*name,FILE*cap,bool&io){TEST_BODY(Max,1,"max");}
template<typename T>void testAdd(T*h,T*d,int repeat,const char*name,FILE*cap,bool&io){TEST_BODY(Add,2,"add");}
#undef TEST_BODY
int main(int argc,char**argv){
  if(argc!=2){std::fprintf(stderr,"Usage: %s <repeat>\n",argv[0]);return 1;}
  errno=0;char*end=nullptr;long count=std::strtol(argv[1],&end,10);
  if(errno || !argv[1][0] || *end || count<=0 || count>INT_MAX){std::fprintf(stderr,"Invalid repeat\n");return 1;}
  int repeat=int(count);
  U64 u[3]={ULONG_MAX,0,0};S64 s[3]={LONG_MAX,LONG_MIN,0};double f[3]={DBL_MAX,DBL_MIN,0};
  U64*du=static_cast<U64*>(std::malloc(sizeof u));
  S64*ds=static_cast<S64*>(std::malloc(sizeof s));
  double*df=static_cast<double*>(std::malloc(sizeof f));
  if(!du||!ds||!df){std::free(du);std::free(ds);std::free(df);std::fprintf(stderr,"Allocation failed\n");return 1;}
  FILE*cap=nullptr;bool io=true;
  if(const char*path=std::getenv("ATOMIC_CAS_CAPTURE")){
    cap=std::fopen(path,"wb");
    if(!cap){std::perror("capture");std::free(du);std::free(ds);std::free(df);return 1;}
    U64 header[4]={0x4341533030303031ULL,BOUND,U64(repeat),9};
    io=std::fwrite(header,sizeof header,1,cap)==1;
    io=(std::fwrite(u,sizeof u,1,cap)==1)&&io;
    io=(std::fwrite(s,sizeof s,1,cap)==1)&&io;
    io=(std::fwrite(f,sizeof f,1,cap)==1)&&io;
  }
  testMin(u,du,repeat,"U64",cap,io);testMin(s,ds,repeat,"S64",cap,io);testMin(f,df,repeat,"F64",cap,io);
  testMax(u+1,du+1,repeat,"U64",cap,io);testMax(s+1,ds+1,repeat,"S64",cap,io);testMax(f+1,df+1,repeat,"F64",cap,io);
  testAdd(u+2,du+2,1,"U64",cap,io);testAdd(s+2,ds+2,1,"S64",cap,io);testAdd(f+2,df+2,1,"F64",cap,io);
  U64 sum=0;for(U64 i=1;i<=BOUND;++i)sum+=i;
  bool error=false;
  if(u[0]!=1||s[0]!=1||f[0]!=1.0){std::printf("atomic min results: %llu %lld %lf\n",u[0],s[0],f[0]);error=true;}
  if(u[1]!=BOUND||s[1]!=BOUND||f[1]!=BOUND){std::printf("atomic max results: %llu %lld %lf\n",u[1],s[1],f[1]);error=true;}
  if(u[2]!=sum||s[2]!=S64(sum)||f[2]!=double(sum)){std::printf("atomic add results: %llu %lld %lf\n",u[2],s[2],f[2]);error=true;}
  if(cap){
    io=(std::fwrite(u,sizeof u,1,cap)==1)&&io;
    io=(std::fwrite(s,sizeof s,1,cap)==1)&&io;
    io=(std::fwrite(f,sizeof f,1,cap)==1)&&io;
    if(std::fclose(cap)!=0)io=false;
  }
  std::free(du);std::free(ds);std::free(df);
  if(!io)std::fprintf(stderr,"Capture write/close failed\n");
  std::puts(error||!io?"FAIL":"PASS");return error||!io?1:0;
}
