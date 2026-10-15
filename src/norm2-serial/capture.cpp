#include "capture.h"
#include <cstdlib>
#include <cstring>
static_assert(sizeof(float)==4 && sizeof(unsigned)==4 && sizeof(double)==8,"capture word sizes");
bool capture_bytes(Capture &c, const void *p, size_t n) {
  if (!c.file) return true;
  if (!c.compare) return std::fwrite(p,1,n,c.file)==n;
  unsigned char bytes[65536];
  const unsigned char *q=static_cast<const unsigned char *>(p);
  while(n) {
    size_t k=n<sizeof(bytes)?n:sizeof(bytes);
    if(std::fread(bytes,1,k,c.file)!=k || std::memcmp(bytes,q,k)) return false;
    n-=k; q+=k;
  }
  return true;
}
bool capture_open(Capture &c, unsigned repeat, unsigned first, unsigned last) {
  const char *out=std::getenv("NORM2_CAPTURE"), *in=std::getenv("NORM2_COMPARE");
  c={nullptr,in!=nullptr};
  if(out && in) return false;
  if(!out && !in) return true;
  c.file=std::fopen(in?in:out,in?"rb":"wb");
  if(!c.file) return false;
  const char magic[8]={'N','O','R','M','2','A','0','1'};
  return capture_bytes(c,magic,8) && capture_bytes(c,&repeat,4) &&
    capture_bytes(c,&first,4) && capture_bytes(c,&last,4);
}
bool capture_input(Capture &c, const float *a, int n) {
  if(!c.file) return true;
  unsigned char codes[65536];
  // Lossless dictionary of ACTUAL float words, not regenerated input.
  for(int base=0;base<n;) {
    int count=n-base<65536?n-base:65536;
    for(int j=0;j<count;j++) {
      float x=a[base+j];
      if(!(x>=0 && x<=6)) return false;
      unsigned char code=static_cast<unsigned char>(x);
      float decoded=static_cast<float>(code);
      if(std::memcmp(&x,&decoded,4)) return false;
      codes[j]=code;
    }
    if(!capture_bytes(c,codes,count)) return false;
    base+=count;
  }
  return true;
}
bool capture_close(Capture &c) {
  if(!c.file) return true;
  bool ok=!std::ferror(c.file);
  if(c.compare && std::fgetc(c.file)!=EOF) ok=false;
  if(std::fclose(c.file)) ok=false;
  c.file=nullptr;
  return ok;
}
