// Shared NVIDIA reader is read-only; its source notice is retained there.
#include "medianfilter.h"
#include "shrUtils.h"
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cerrno>
#include <climits>
#include <stdexcept>

std::vector<unsigned int> loadImage(const char *path,unsigned &width,unsigned &height) {
  // Validate before the legacy parser's unsafe EOF loop/allocation paths.
  FILE *file=std::fopen(path,"rb");
  if(!file) throw std::runtime_error("Cannot open image");
  char line[64];
  unsigned values[3]={0,0,0},count=0;
  bool good=std::fgets(line,sizeof(line),file) &&
    (!std::strcmp(line,"P6\n") || !std::strcmp(line,"P6\r\n"));
  while(good && count<3) {
    if(!std::fgets(line,sizeof(line),file) || !std::strchr(line,'\n')) { good=false; break; }
    if(line[0]=='#') continue;
    char *at=line;
    while(*at) {
      while(*at==' ' || *at=='\t' || *at=='\r' || *at=='\n') ++at;
      if(!*at) break;
      char *end=nullptr; errno=0;
      unsigned long value=std::strtoul(at,&end,10);
      if(errno || *at=='-' || end==at || value>UINT_MAX || count==3) { good=false; break; }
      values[count++]=static_cast<unsigned>(value); at=end;
    }
  }
  long payload=std::ftell(file);
  if(std::fseek(file,0,SEEK_END)) good=false;
  long bytes=std::ftell(file);
  std::fclose(file);
  if(!good || count!=3 || !values[0] || !values[1] ||
     values[0]>1920 || values[1]>1080 || !values[2] || values[2]>255 ||
     payload<0 || bytes<payload ||
     static_cast<unsigned long>(bytes-payload)<3ul*values[0]*values[1])
    throw std::runtime_error("Invalid/truncated P6 image or dimensions exceed 1920x1080");
  unsigned char *raw=nullptr; width=0; height=0;
  if(shrLoadPPM4ub(path,&raw,&width,&height)!=shrTRUE) {
    std::free(raw); throw std::runtime_error("PPM load failed");
  }
  std::vector<unsigned int> input;
  try { input.resize(static_cast<size_t>(width)*height); }
  catch(...) { std::free(raw); throw; }
  for(size_t i=0;i<input.size();++i)
    input[i]=static_cast<unsigned>(raw[4*i]) |
             (static_cast<unsigned>(raw[4*i+1])<<8) |
             (static_cast<unsigned>(raw[4*i+2])<<16);
  std::free(raw);
  return input;
}
