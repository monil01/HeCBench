#include "scatter.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
static bool parse(const char*s,int64_t limit,int64_t *v){char*e;errno=0;long long x=std::strtoll(s,&e,10);if(errno||e==s||*e||x<1||x>limit)return false;*v=x;return true;}
static bool field(FILE*f,const void*p,size_t n,bool cmp){
 if(!f)return true;
 if(!cmp)return std::fwrite(p,1,n,f)==n;
 const unsigned char*b=(const unsigned char*)p;unsigned char buf[65536];
 while(n){size_t take=n<sizeof(buf)?n:sizeof(buf);if(std::fread(buf,1,take,f)!=take||std::memcmp(buf,b,take))return false;n-=take;b+=take;}return true;
}
static bool one_type(int type,int64_t n,int repeat,FILE*f,bool cmp){
 size_t width=type_width(type),idx_bytes=size_t(n)*8,bytes=size_t(n)*width;
 int64_t *h_idx=(int64_t*)std::malloc(idx_bytes);
 void *h_src=std::malloc(bytes),*h_out=std::malloc(bytes);
 int64_t *d_idx=(int64_t*)std::malloc(idx_bytes);
 void *d_src=std::malloc(bytes),*d_out=std::malloc(bytes);
 bool ok=h_idx&&h_src&&h_out&&d_idx&&d_src&&d_out;
 if(ok){
  source_initialize(type,n,h_idx,h_src);
  std::memcpy(d_idx,h_idx,idx_bytes);std::memcpy(d_src,h_src,bytes);
  bool input_copies=!std::memcmp(d_idx,h_idx,idx_bytes)&&!std::memcmp(d_src,h_src,bytes);
  int64_t time=0;
  for(int i=0;i<repeat;i++){
   std::memset(d_out,0,bytes); // Original clear is OUTSIDE every timed interval.
   auto start=std::chrono::steady_clock::now();
   scatter_copy(type,n,d_idx,d_src,d_out);
   auto end=std::chrono::steady_clock::now();
   time+=std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
  }
  std::printf("Average execution time of serial scatter (thrust::scatter reference): %f (us)\n",(time*1e-3f)/repeat);
  std::memcpy(h_out,d_out,bytes);
  if(type==0&&std::getenv("SCATTER_TEST_CORRUPT"))((unsigned char*)h_out)[0]^=1;
  bool output_copy=!std::memcmp(h_out,d_out,bytes);
  bool native=source_native_check(type,n,h_out);
  ok=input_copies&&output_copy&&native&&scatter_calls(type)==unsigned(repeat);
  std::printf("%s\n\n",ok?"PASS":"FAIL");
  uint64_t record[4]={unsigned(type),width,scatter_calls(type),ok?1ULL:0ULL};
  ok=field(f,record,sizeof(record),cmp)&&field(f,h_idx,idx_bytes,cmp)&&field(f,h_src,bytes,cmp)&&field(f,h_out,bytes,cmp)&&ok;
 }else std::fprintf(stderr,"allocation failed\n");
 std::free(h_idx);std::free(h_src);std::free(h_out);std::free(d_idx);std::free(d_src);std::free(d_out);
 return ok;
}
int main(int argc,char**argv){
 int64_t n,repeat;
 if(argc!=3||!parse(argv[1],INT64_MAX/8,&n)||uint64_t(n)>SIZE_MAX/8||!parse(argv[2],INT_MAX,&repeat)){
  std::fprintf(stderr,"Usage: %s <number of elements> <repeat>\n",argv[0]);return 1;
 }
 const char *path=std::getenv("SCATTER_CAPTURE"),*comparison=std::getenv("SCATTER_COMPARE");
 if(path&&comparison)return 3;
 if(comparison)path=comparison;
 FILE*f=path?std::fopen(path,comparison?"rb":"wbx"):nullptr;
 if(path&&!f)return 3;
 uint64_t header[4]={0x5343544852555354ULL,uint64_t(n),uint64_t(repeat),6};
 bool ok=field(f,header,sizeof(header),comparison);
 const char *labels[]={"INT8 scatter","INT16 scatter","INT32 scatter","INT64 scatter","FP32 scatter","FP64 scatter"};
 for(int type=0;ok&&type<6;type++){std::puts(labels[type]);ok=one_type(type,n,int(repeat),f,comparison);}
 if(f){
  if(comparison&&(std::fgetc(f)!=EOF||std::ferror(f)))ok=false;
  if(!comparison&&std::fflush(f))ok=false;
  if(std::fclose(f))ok=false;
 }
 return ok?0:2;
}
