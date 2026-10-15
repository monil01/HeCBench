#include "capture.h"
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
void Capture::bytes(const void* data, size_t size) {
  if (!file_) return;
  unsigned char buffer[1024];
  if (size>sizeof(buffer)) throw std::runtime_error("invalid capture record size");
  if (compare_) {
    if (std::fread(buffer,1,size,file_)!=size || std::memcmp(buffer,data,size))
      throw std::runtime_error("actual/source evidence byte mismatch");
  } else if (std::fwrite(data,1,size,file_)!=size) throw std::runtime_error("capture write failed");
}
Capture::Capture() {
  const char* out=std::getenv("LCI_CAPTURE");
  const char* in=std::getenv("LCI_COMPARE");
  if (out && in) throw std::runtime_error("capture and comparison mutually exclusive");
  if (!out && !in) return;
  compare_=in!=nullptr;
  file_=std::fopen(compare_?in:out,compare_?"rb":"wbx");
  if (!file_) throw std::runtime_error("cannot open evidence path");
  uint32_t h[4]={0x4c434931u,64u,1999u,1u};
  try { bytes(h,sizeof(h)); }
  catch (...) { std::fclose(file_); file_=nullptr; throw; }
}
Capture::~Capture() { if (file_) std::fclose(file_); }
void Capture::record(int seed,double t,const double* c,const double* n) {
  uint32_t s=uint32_t(seed);
  bytes(&s,sizeof(s)); bytes(&t,sizeof(t)); bytes(c,65*sizeof(double)); bytes(n,64*sizeof(double));
}
void Capture::finish(int seed,const double* c) {
  if (!file_) return;
  uint32_t s=uint32_t(seed);
  bytes(&s,sizeof(s)); bytes(c,65*sizeof(double));
  if (compare_ && std::fgetc(file_)!=EOF) throw std::runtime_error("extra capture bytes");
  int rc=std::fclose(file_); file_=nullptr;
  if (rc) throw std::runtime_error("capture close failed");
  std::puts("All-call input/RHS/seed evidence: PASS");
}
