// Untimed complete-array evidence, never used by the production kernel.
#include "capture.h"
#include <cstdio>
#include <cstdlib>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <string>
#include <stdexcept>
#include <vector>
#include <algorithm>
static void transfer(FILE*f,const void*p,size_t bytes,bool write){
  if(write){if(std::fwrite(p,1,bytes,f)!=bytes)throw std::runtime_error("Capture write failed");}
  else{
    std::vector<unsigned char> chunk(1<<20);const unsigned char*actual=static_cast<const unsigned char*>(p);
    for(size_t pos=0;pos<bytes;){size_t n=std::min(chunk.size(),bytes-pos);
      if(std::fread(chunk.data(),1,n,f)!=n||std::memcmp(chunk.data(),actual+pos,n))throw std::runtime_error("Full actual LayerNorm capture mismatch");
      pos+=n;}
  }
}
void capture_layernorm(int phase,int block,int repeat,size_t B,size_t T,size_t C,
 const float*inp,const float*w,const float*b,const float*ref,const float*m,const float*s,
 const float*out,const float*dm,const float*ds){
  const char*base=std::getenv("LAYERNORM_CAPTURE");if(!base)return;
  std::string prefix=std::string(base)+"."+std::to_string(B)+"."+std::to_string(T)+"."+std::to_string(C);
  std::string name=prefix+".state";FILE*f=std::fopen(name.c_str(),"rb");bool write=false;
  if(!f){if(errno!=ENOENT)throw std::runtime_error("Cannot read capture");f=std::fopen(name.c_str(),"wbx");write=true;}
  if(!f)throw std::runtime_error("Cannot create capture");
  uint64_t h[8]={0x4c415945524eULL,1,B,T,C,0,32,6};
  try{
    transfer(f,h,sizeof(h),write);
    const float*arrays[9]={inp,w,b,ref,m,s,out,dm,ds};
    const size_t sizes[9]={B*T*C,C,C,B*T*C,B*T,B*T,B*T*C,B*T,B*T};
    for(int i=0;i<9;++i)transfer(f,arrays[i],sizes[i]*4,write);
    if(!write&&std::fgetc(f)!=EOF)throw std::runtime_error("Extra capture bytes");
  }catch(...){std::fclose(f);throw;}
  if(std::fclose(f))throw std::runtime_error("Capture close failed");
  const char*label=std::getenv("LAYERNORM_RUN");if(!label)label="native";
  f=std::fopen((prefix+"."+label+".events").c_str(),"a");if(!f)throw std::runtime_error("Cannot open case ledger");
  int n=std::fprintf(f,"phase=%d block=%d repeat=%d rows=%zu channels=%zu complete_actual_values=%zu %s PASS\n",phase,block,repeat,B*T,C,3*B*T*C+2*C+4*B*T,write?"WRITE":"BYTE_EXACT_COMPARE");
  int closed=std::fclose(f);if(n<0||closed)throw std::runtime_error("Case ledger write failed");
}
