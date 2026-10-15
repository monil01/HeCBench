#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
// All six actual arrays, outside timers. Compare mode never creates a second
// large file: each byte must equal the already retained complete raw capture.
bool capture(int size,int repeat,const float*lo,const float*hi,const float*scale,
             const int32_t*zp,const float*ref,const int32_t*zref){
 const char*write=std::getenv("ZEROPOINT_CAPTURE");
 const char*compare=std::getenv("ZEROPOINT_COMPARE");
 if(write&&compare){std::fprintf(stderr,"Choose capture OR compare\n");return false;}
 if(!write&&!compare)return true;
 FILE*f=std::fopen(write?write:compare,write?"wb":"rb");
 if(!f){std::perror("capture");return false;}
 // Repeat is not an array property; retained header stores shape and ABI only.
 // The actual repeat count is part of the log/command/process receipts.
 (void)repeat;
 uint64_t header[4]={0x5a50303030303031ULL,uint64_t(size),6,4};
 const void*fields[7]={header,lo,hi,scale,zp,ref,zref};
 bool ok=true;size_t total=0;
 for(unsigned k=0;k<7;++k){
  const unsigned char*p=static_cast<const unsigned char*>(fields[k]);
  size_t bytes=k?size_t(size)*4:sizeof header;
  if(write){if(std::fwrite(p,1,bytes,f)!=bytes)ok=false;}
  else{
   unsigned char buf[65536];
   for(size_t pos=0;pos<bytes;){size_t n=bytes-pos;if(n>sizeof buf)n=sizeof buf;
    if(std::fread(buf,1,n,f)!=n){ok=false;break;}
    if(std::memcmp(buf,p+pos,n))ok=false;
    pos+=n;
   }
  }
  total+=bytes;
 }
 if(compare&&std::fgetc(f)!=EOF)ok=false;
 if(std::fclose(f)!=0)ok=false;
 std::fprintf(stderr,"Complete six-field %s: %s; bytes=%zu\n",write?"capture":"compare",ok?"PASS":"FAIL",total);
 return ok;
}
