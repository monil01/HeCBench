#include "state_io.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <cstdint>
#include <climits>
static_assert(sizeof(int)==4&&CHAR_BIT==8,"Original int32 ABI required");
bool stencil_state(const int*a,const int*b,int length,int repeat){
  const char*path=std::getenv("STENCIL1D_STATE_FILE");if(!path||!*path)return true;
  FILE*f=std::fopen(path,"rb");bool compare=f!=nullptr;
  if(!f){if(errno!=ENOENT)return false;f=std::fopen(path,"wbx");if(!f)return false;}
  std::uint64_t h[6]={0x535431,1,(std::uint64_t)length,(std::uint64_t)repeat,7,256},got[6];
  bool ok=compare?(std::fread(got,sizeof(h),1,f)==1&&std::memcmp(got,h,sizeof(h))==0):std::fwrite(h,sizeof(h),1,f)==1;
  int buffer[16384];const int*fields[2]={a,b};
  for(int j=0;j<2&&ok;++j)for(int i=0,total=length+(j==0?7:0);i<total&&ok;){
    size_t count=(total-i)<16384?total-i:16384;
    if(compare)ok=std::fread(buffer,sizeof(int),count,f)==count&&std::memcmp(buffer,fields[j]+i,count*sizeof(int))==0;
    else ok=std::fwrite(fields[j]+i,sizeof(int),count,f)==count;
    i+=count;
  }
  if(compare&&ok)ok=std::fgetc(f)==EOF&&!std::ferror(f);
  if(std::fclose(f)!=0)ok=false;
  std::fprintf(stderr,"Stencil1D actual-state %s all input/final length=%d repeat=%d %s\n",compare?"FULL_BYTE_COMPARE":"WRITE",length,repeat,ok?"PASS":"FAIL");
  return ok;
}
