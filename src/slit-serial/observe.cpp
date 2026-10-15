#include "fft.h"
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <stdexcept>
// Evidence I/O is outside timed transforms and never supplies production data.
void slit_observe(const char* field,const void* data,size_t bytes) {
  const char* capture=std::getenv("SLIT_CAPTURE_DIR");
  const char* compare=std::getenv("SLIT_COMPARE_DIR");
  if(!capture&&!compare) return;
  if(capture&&compare) throw std::runtime_error("capture and compare modes are mutually exclusive");
  char path[4096];
  if(std::snprintf(path,sizeof(path),"%s/%s.bin",capture?capture:compare,field)>=(int)sizeof(path)) throw std::runtime_error("evidence path too long");
  FILE* f=std::fopen(path,capture?"wbx":"rb");
  if(!f) throw std::runtime_error("cannot open evidence field (exclusive capture/read compare)");
  bool ok=true;
  if(capture) ok=std::fwrite(data,1,bytes,f)==bytes;
  else {
    unsigned char chunk[65536];const unsigned char* p=(const unsigned char*)data;
    for(size_t offset=0;offset<bytes&&ok;) {
      size_t n=bytes-offset;if(n>sizeof(chunk)) n=sizeof(chunk);
      ok=std::fread(chunk,1,n,f)==n&&std::memcmp(chunk,p+offset,n)==0;offset+=n;
    }
    if(ok) ok=std::fgetc(f)==EOF&&!std::ferror(f);
  }
  if(std::fclose(f)) ok=false;
  if(!ok) throw std::runtime_error("evidence field I/O or whole actual byte comparison failed");
  std::printf("Evidence %s bytes=%zu %s PASS\n",field,bytes,capture?"capture":"whole-compare");
}
