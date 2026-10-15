#include "capture.h"
#include <algorithm>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
Capture::Capture(int height,int width,int repeat):count_(size_t(height)*width) {
  const char* out=std::getenv("GABOR_CAPTURE");const char* in=std::getenv("GABOR_COMPARE");
  if(out&&in) throw std::runtime_error("capture and compare mutually exclusive");
  if(!out&&!in) return;
  compare_=in!=nullptr;path_=compare_?in:out;
  file_=std::fopen(path_.c_str(),compare_?"rb":"wbx");
  if(!file_) throw std::runtime_error("cannot open evidence path");
  uint32_t h[5]={0x47414252u,uint32_t(height),uint32_t(width),uint32_t(repeat),2},saved[5];
  bool ok=compare_?(std::fread(saved,sizeof(saved),1,file_)==1&&!std::memcmp(h,saved,sizeof(h)))
                  :std::fwrite(h,sizeof(h),1,file_)==1;
  if(!ok) {std::fclose(file_);file_=nullptr;throw std::runtime_error("evidence header mismatch/write failure");}
}
Capture::~Capture() {if(file_) std::fclose(file_);}
void Capture::bytes(const double* field) {
  if(!file_) return;
  double buffer[2048];
  for(size_t i=0;i<count_;) {
    size_t n=std::min(size_t(2048),count_-i);
    if(compare_) {
      if(std::fread(buffer,8,n,file_)!=n || std::memcmp(buffer,field+i,n*8))
        throw std::runtime_error("complete actual field byte mismatch");
    } else if(std::fwrite(field+i,8,n,file_)!=n) throw std::runtime_error("field capture write failed");
    i+=n;
  }
}
void Capture::reference(const double* field) {bytes(field);}
void Capture::first(const double* field) {
  if(!enabled()) return;
  bytes(field);
  if(compare_ && std::fgetc(file_)!=EOF) throw std::runtime_error("extra evidence bytes");
  int rc=std::fclose(file_);file_=nullptr;
  if(rc) throw std::runtime_error("first actual field close failed");
  if(!compare_) {
    FILE* ready=std::fopen((path_+".ready").c_str(),"wx");
    if(!ready) throw std::runtime_error("cannot create ready marker");
    int written=std::fputs("actual source-host and first production fields CLOSED\n",ready);
    int closed=std::fclose(ready);
    if(written==EOF||closed) throw std::runtime_error("ready marker write failed");
  }
  std::puts("Full actual first-field snapshot: CLOSED");std::fflush(stdout);
}
void Capture::final(const double* field) {
  if(!enabled()) return;
  file_=std::fopen(path_.c_str(),"rb");
  if(!file_) throw std::runtime_error("cannot reopen actual first field");
  uint64_t offset=20u+uint64_t(count_)*8;
  if(offset>LONG_MAX||std::fseek(file_,long(offset),SEEK_SET)) throw std::runtime_error("actual first-field seek failed");
  compare_=true;bytes(field);
  if(std::fgetc(file_)!=EOF) throw std::runtime_error("extra final evidence bytes");
  int rc=std::fclose(file_);file_=nullptr;
  if(rc) throw std::runtime_error("final field close failed");
  std::puts("Full final actual field equals first actual snapshot: PASS");
}
