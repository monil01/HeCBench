#include "axpby.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
struct Capture {FILE *file=nullptr;bool compare=false;off_t output_start=0,end=0;uint64_t words=0;unsigned cases=0;};
static_assert(sizeof(float)==4&&sizeof(Work)==48,"capture host word sizes");
static bool bytes(Capture *c,const void *p,size_t n,bool compare){
  if(!c->file)return true;
  if(!compare)return std::fwrite(p,1,n,c->file)==n;
  const unsigned char *q=static_cast<const unsigned char *>(p);unsigned char b[65536];
  while(n){size_t k=n<sizeof(b)?n:sizeof(b);if(std::fread(b,1,k,c->file)!=k||std::memcmp(b,q,k))return false;q+=k;n-=k;}
  return true;
}
Capture *capture_open(Tensor *tensors,int ntensors){
  const char *write=std::getenv("AXPBY_CAPTURE"),*read=std::getenv("AXPBY_COMPARE");
  if(write&&read)return nullptr;
  Capture *c=new(std::nothrow) Capture;if(!c)return nullptr;
  if(!write&&!read)return c;
  c->compare=read!=nullptr;c->file=std::fopen(read?read:write,read?"rb":"w+bx");
  if(!c->file){delete c;return nullptr;}
  const uint64_t magic=0x4158504259413031ULL;uint32_t n=ntensors;
  bool ok=bytes(c,&magic,8,c->compare)&&bytes(c,&n,4,c->compare);
  for(int t=0;ok&&t<ntensors;t++){
    uint64_t length=tensors[t].length;
    uint32_t align=(reinterpret_cast<uintptr_t>(tensors[t].x)&15)|((reinterpret_cast<uintptr_t>(tensors[t].y)&15)<<4)|((reinterpret_cast<uintptr_t>(tensors[t].out)&15)<<8);
    ok=bytes(c,&length,8,c->compare)&&bytes(c,&align,4,c->compare)&&bytes(c,tensors[t].x,length*4,c->compare)&&bytes(c,tensors[t].y,length*4,c->compare);
    c->words+=length;
  }
  c->output_start=ftello(c->file);c->end=c->output_start;
  if(c->output_start<0)ok=false;
  if(!ok){std::fclose(c->file);delete c;return nullptr;}
  return c;
}
bool capture_outputs(Capture *c,const Tensor *tensors,int ntensors,int chunk,const Work &work,int noop,bool native){
  if(!c||!c->file)return c!=nullptr;
  bool compare=c->compare||c->cases>0;
  if(fseeko(c->file,c->output_start,SEEK_SET))return false;
  for(int t=0;t<ntensors;t++)if(!bytes(c,tensors[t].out,size_t(tensors[t].length)*4,compare))return false;
  if(c->cases==0)c->end=ftello(c->file);
  if(fseeko(c->file,c->end,SEEK_SET))return false;
  uint32_t fields[3]={uint32_t(chunk),uint32_t(noop),uint32_t(native)};
  if(!bytes(c,&work,48,c->compare)||!bytes(c,fields,12,c->compare))return false;
  c->end=ftello(c->file);++c->cases;return c->end>=0;
}
bool capture_close(Capture *c){
  if(!c)return false;
  bool ok=true;
  if(c->file){if(c->cases!=13||std::ferror(c->file))ok=false;if(c->compare&&std::fgetc(c->file)!=EOF)ok=false;if(std::fclose(c->file))ok=false;}
  delete c;return ok;
}
