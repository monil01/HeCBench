#include "state_io.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <vector>
bool asmooth_state(int dim,int threshold,int radius,int repeat,const float* original,const float* img,const float* norm,const float* out,const int* box){
  const char* path=std::getenv("ASMOOTH_STATE_FILE");if(!path)return true;
  std::vector<unsigned char> chunk;try{chunk.resize(1<<20);}catch(...){return false;}
  FILE*f=std::fopen(path,"rb");bool writing=false;
  if(!f){if(errno!=ENOENT)return false;f=std::fopen(path,"wbx");writing=true;}
  if(!f){std::perror("ASmooth state open");return false;}
  std::uint64_t n=std::uint64_t(dim)*dim,header[8]={0x41534d31,1,(unsigned)dim,(unsigned)threshold,(unsigned)radius,(unsigned)repeat,5,n};
  bool ok=true;
  if(writing)ok=std::fwrite(header,sizeof header,1,f)==1;
  else{std::uint64_t old[8];ok=std::fread(old,sizeof old,1,f)==1&&std::memcmp(old,header,sizeof header)==0;}
  const void* fields[5]={original,img,norm,out,box};
  for(int field=0;field<5&&ok;++field){std::size_t bytes=std::size_t(n)*4;const unsigned char*p=static_cast<const unsigned char*>(fields[field]);
    if(writing)ok=std::fwrite(p,1,bytes,f)==bytes;
    else for(std::size_t at=0;at<bytes&&ok;){std::size_t count=bytes-at<chunk.size()?bytes-at:chunk.size();ok=std::fread(chunk.data(),1,count,f)==count&&std::memcmp(chunk.data(),p+at,count)==0;at+=count;}
  }
  if(!writing)ok=ok&&std::fgetc(f)==EOF&&!std::ferror(f);
  if(std::fclose(f))ok=false;
  if(ok)std::fprintf(stderr,"ASmooth actual-state %s dimension=%d threshold=%d radius=%d repeat=%d fields=5 values=%llu\n",writing?"WRITE":"FULL_BYTE_COMPARE",dim,threshold,radius,repeat,(unsigned long long)(5*n));
  else std::fprintf(stderr,"ASmooth complete-state write/compare failed\n");
  return ok;
}
