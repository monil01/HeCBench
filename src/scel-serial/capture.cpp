#include "capture.h"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
void Capture::bytes(const void* data,size_t n) {
  if(!file_) return;
  const unsigned char* source=static_cast<const unsigned char*>(data);
  unsigned char buffer[16384];
  while(n) {
    size_t count=std::min(n,sizeof(buffer));
    if(compare_) {
      if(std::fread(buffer,1,count,file_)!=count || std::memcmp(buffer,source,count))
        throw std::runtime_error("complete actual evidence differs");
    } else if(std::fwrite(source,1,count,file_)!=count) throw std::runtime_error("capture write failed");
    n-=count;source+=count;
  }
}
Capture::Capture(int outer,int inner,int repeat) {
  const char* out=std::getenv("SCEL_CAPTURE");const char* in=std::getenv("SCEL_COMPARE");
  if(out && in) throw std::runtime_error("capture and compare mutually exclusive");
  if(!out && !in) return;
  compare_=in!=nullptr;file_=std::fopen(compare_?in:out,compare_?"rb":"wbx");
  if(!file_) throw std::runtime_error("cannot open evidence path");
  uint32_t h[5]={0x5343454cu,uint32_t(outer),uint32_t(inner),uint32_t(repeat),3};
  try { bytes(h,sizeof(h)); } catch(...) {std::fclose(file_);file_=nullptr;throw;}
}
Capture::~Capture() {if(file_) std::fclose(file_);}
void Capture::inputs(const float* x,const float* y,size_t count) {bytes(x,count*4);bytes(y,count*4);}
void Capture::output(int logD,int unjoined,const float* out,size_t count) {
  uint32_t mode[2]={uint32_t(logD),uint32_t(unjoined)};bytes(mode,sizeof(mode));bytes(out,count*4);
}
void Capture::finish() {
  if(!file_) return;
  if(compare_ && std::fgetc(file_)!=EOF) throw std::runtime_error("extra evidence bytes");
  int rc=std::fclose(file_);file_=nullptr;
  if(rc) throw std::runtime_error("evidence close failed");
  std::puts("Full input/all-three-mode evidence: PASS");
}
