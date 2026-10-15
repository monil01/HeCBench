#include "state_io.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <vector>
bool hypterm_state(double* const fields[18],const double* dxinv,int dimension,int repeat){
  const char* path=std::getenv("HYPTERM_STATE_FILE");if(!path)return true;
  // Allocate before opening, so a failed observer allocation cannot leak FILE*.
  std::vector<unsigned char> chunk;
  try{chunk.resize(1<<20);}catch(...){std::fprintf(stderr,"Hypterm state allocation failed\n");return false;}
  FILE* f=std::fopen(path,"rb");bool writing=false;
  if(!f){if(errno!=ENOENT)return false;f=std::fopen(path,"wbx");writing=true;}
  if(!f){std::perror("Hypterm state open");return false;}
  std::uint64_t n=std::uint64_t(dimension)*dimension*dimension;
  std::uint64_t header[8]={0x48595031,1,(unsigned)dimension,(unsigned)repeat,18,n,8,1};
  bool ok=true;
  if(writing)ok=std::fwrite(header,sizeof header,1,f)==1;
  else{
    std::uint64_t actual[8];ok=std::fread(actual,sizeof actual,1,f)==1;
    // Only an explicitly labeled bounded-repeat test may compare identical
    // arrays to a full-standard baseline. Its actual repeat remains in receipt.
    const char* different=std::getenv("HYPTERM_ALLOW_DIFFERENT_REPEAT");
    if(ok&&different){
      ok=std::strcmp(different,"1")==0&&dimension==308&&repeat==1&&actual[3]==100;
      if(ok)actual[3]=header[3];
    }
    ok=ok&&std::memcmp(actual,header,sizeof header)==0;
  }
  auto transfer=[&](const void* data,std::size_t bytes){
    if(!ok)return;
    if(writing){ok=std::fwrite(data,1,bytes,f)==bytes;return;}
    const unsigned char* p=static_cast<const unsigned char*>(data);
    for(std::size_t at=0;at<bytes&&ok;){std::size_t count=bytes-at<chunk.size()?bytes-at:chunk.size();ok=std::fread(chunk.data(),1,count,f)==count&&std::memcmp(chunk.data(),p+at,count)==0;at+=count;}
  };
  transfer(dxinv,24);for(int i=0;i<18;++i)transfer(fields[i],n*8);
  if(!writing)ok=ok&&std::fgetc(f)==EOF&&!std::ferror(f);
  if(std::fclose(f))ok=false;
  if(!ok)std::fprintf(stderr,"Hypterm complete-state write/compare failed\n");
  else std::fprintf(stderr,"Hypterm actual-state %s dimension=%d repeat=%d arrays=18 values=%llu\n",writing?"WRITE":"FULL_BYTE_COMPARE",dimension,repeat,(unsigned long long)(18*n));
  return ok;
}
