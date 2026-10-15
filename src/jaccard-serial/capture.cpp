#include "pipeline.h"
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
void save_field(const char* root,const char* name,const void* data,unsigned long long bytes) {
  if(!root)return;
  std::filesystem::create_directories(root);
  std::string path=std::string(root)+"/"+name;
  FILE* f=std::fopen(path.c_str(),"rb");bool prior=f!=nullptr;
  if(!f)f=std::fopen(path.c_str(),"wbx");
  if(!f)throw std::runtime_error("cannot open "+path);
  const unsigned char* actual=static_cast<const unsigned char*>(data);
  unsigned char buffer[65536];bool ok=true;
  for(unsigned long long at=0;at<bytes;) {
    size_t n=bytes-at<sizeof buffer?size_t(bytes-at):sizeof buffer;
    if(prior){if(std::fread(buffer,1,n,f)!=n||std::memcmp(buffer,actual+at,n))ok=false;}
    else if(std::fwrite(actual+at,1,n,f)!=n)ok=false;
    at+=n;
  }
  if(prior&&std::fgetc(f)!=EOF)ok=false;
  if(std::fclose(f))ok=false;
  if(!ok)throw std::runtime_error("WHOLE capture mismatch "+path);
  std::printf("capture %s bytes=%llu %s\n",name,bytes,prior?"whole-byte-identical":"written");
}
