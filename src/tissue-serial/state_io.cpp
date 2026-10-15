#include "state_io.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cerrno>
#include <climits>
#include <limits>
static_assert(sizeof(float)==4&&sizeof(int)==4&&CHAR_BIT==8&&std::numeric_limits<float>::is_iec559,"Original float32/int32 ABI required");
bool tissue_state(const int*points,const float*g,const float*b,const float*ct,const float*previous,const float*q,const float*gold,const float*warm,int dim,int repeat){
  const char*path=std::getenv("TISSUE_STATE_FILE");if(!path||!*path)return true;
  FILE*f=std::fopen(path,"rb");bool compare=f!=nullptr;
  if(!f){if(errno!=ENOENT)return false;f=std::fopen(path,"wbx");if(!f)return false;}
  std::uint64_t h[8]={0x54495331,1,(std::uint64_t)dim,(std::uint64_t)repeat,32768,4,2,8},got[8];
  bool ok=compare?(std::fread(got,sizeof(h),1,f)==1&&std::memcmp(h,got,sizeof(h))==0):std::fwrite(h,sizeof(h),1,f)==1;
  const void*fields[8]={points,g,b,ct,previous,q,gold,warm};
  const size_t bytes[8]={393216,262144,262144,131072,131072,131072,131072,131072};
  unsigned char buffer[65536];
  for(int field=0;field<8&&ok;++field)for(size_t offset=0;offset<bytes[field]&&ok;){
    size_t count=bytes[field]-offset;if(count>sizeof(buffer))count=sizeof(buffer);
    const unsigned char*data=static_cast<const unsigned char*>(fields[field])+offset;
    if(compare)ok=std::fread(buffer,1,count,f)==count&&std::memcmp(buffer,data,count)==0;
    else ok=std::fwrite(data,1,count,f)==count;
    offset+=count;
  }
  if(compare&&ok)ok=std::fgetc(f)==EOF&&!std::ferror(f);
  if(std::fclose(f)!=0)ok=false;
  std::fprintf(stderr,"Tissue actual-state %s dimension=%d repeat=%d ALL8arrays %s\n",compare?"FULL_BYTE_COMPARE":"WRITE",dim,repeat,ok?"PASS":"FAIL");
  return ok;
}
