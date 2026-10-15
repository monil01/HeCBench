#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
// One complete per-type file only. Compare mode dedups ONLY exact actual bytes.
bool capture(unsigned type,int n,const void*input,const void*output,const void*ref,size_t stride){
 const char*w=std::getenv("COORDINATES_CAPTURE");const char*r=std::getenv("COORDINATES_COMPARE");
 if(w&&r){std::fprintf(stderr,"Choose capture or compare\n");return false;}
 if(!w&&!r)return true;
 char path[4096];int len=std::snprintf(path,sizeof path,"%s.%s.bin",w?w:r,type==0?"f64":"f32");
 if(len<0||size_t(len)>=sizeof path){std::fprintf(stderr,"Capture path too long\n");return false;}
 FILE*f=std::fopen(path,w?"wb":"rb");if(!f){std::perror("capture");return false;}
 uint64_t h[4]={0x434f4f5244303031ULL,type,uint64_t(n),stride};
 const void*fields[]={h,input,output,ref};bool ok=true;size_t total=0;
 for(unsigned k=0;k<4;++k){
  size_t bytes=k?size_t(n)*stride:sizeof h;
  const unsigned char*p=static_cast<const unsigned char*>(fields[k]);
  if(w){if(std::fwrite(p,1,bytes,f)!=bytes)ok=false;}
  else{unsigned char buf[65536];for(size_t pos=0;pos<bytes;){
   size_t count=bytes-pos;if(count>sizeof buf)count=sizeof buf;
   if(std::fread(buf,1,count,f)!=count){ok=false;break;}
   if(std::memcmp(buf,p+pos,count))ok=false;
   pos+=count;
  }}
  total+=bytes;
 }
 if(r&&std::fgetc(f)!=EOF)ok=false;
 if(std::fclose(f)!=0)ok=false;
 std::fprintf(stderr,"Complete %s %s: %s; bytes=%zu\n",type==0?"FP64":"FP32",w?"capture":"compare",ok?"PASS":"FAIL",total);
 return ok;
}
