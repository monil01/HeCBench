#include "state_io.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <cstdint>
#include <limits>
static_assert(sizeof(double)==8&&std::numeric_limits<double>::is_iec559,"Source FP64 ABI required");
bool vg_state(double*fields[8],const int dims[3],int repeat,int size){
  const char*path=std::getenv("VANGENUCHTEN_STATE_FILE");
  if(!path||!*path)return true;
  FILE*f=std::fopen(path,"rb");bool compare=f!=nullptr;
  if(!f){if(errno!=ENOENT)return false;f=std::fopen(path,"wbx");if(!f)return false;}
  std::uint64_t h[8]={0x564731,1,(std::uint64_t)dims[0],(std::uint64_t)dims[1],(std::uint64_t)dims[2],(std::uint64_t)repeat,(std::uint64_t)size,8},got[8];
  bool ok=compare?(std::fread(got,sizeof(h),1,f)==1&&std::memcmp(got,h,sizeof(h))==0):std::fwrite(h,sizeof(h),1,f)==1;
  double buffer[8192];
  for(int field=0;field<8&&ok;++field)for(int offset=0;offset<size&&ok;){
    size_t count=(size-offset)<8192?size-offset:8192;
    if(compare)ok=std::fread(buffer,sizeof(double),count,f)==count&&std::memcmp(buffer,fields[field]+offset,count*sizeof(double))==0;
    else ok=std::fwrite(fields[field]+offset,sizeof(double),count,f)==count;
    offset+=count;
  }
  if(compare&&ok)ok=std::fgetc(f)==EOF&&!std::ferror(f);
  if(std::fclose(f)!=0)ok=false;
  std::fprintf(stderr,"vanGenuchten actual-state %s arrays=8 values=%llu %s\n",compare?"FULL_BYTE_COMPARE":"WRITE",(unsigned long long)size*8,ok?"PASS":"FAIL");
  return ok;
}
