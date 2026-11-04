#include "audit.h"
#include "kernel.h"
#include <algorithm>
#include <cerrno>
#include <cfenv>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void require(bool ok,const char *why) {if(!ok)throw std::runtime_error(why);}
// Independent glibc recurrence, NOT used to initialize any production array.
uint32_t rng_state[31];unsigned rng_pos;
uint32_t next_rng() {
  uint32_t x=rng_state[rng_pos]+rng_state[(rng_pos+28)%31];
  rng_state[rng_pos]=x;rng_pos=(rng_pos+1)%31;return x>>1;
}
size_t n,base_n,seen;int width,vec,repetitions,stage_seen,case_id;
uint64_t draw_total,draw_start;
std::vector<uint64_t> ones;
FILE *archive=nullptr;bool writing=false;
void bytes(const void *data,size_t count) {
  if(!archive || count==0)return;
  if(writing)require(fwrite(data,1,count,archive)==count,"capture write");
  else {
    unsigned char buffer[65536];const unsigned char *p=static_cast<const unsigned char*>(data);
    while(count) {
      size_t amount=std::min(count,sizeof(buffer));
      require(fread(buffer,1,amount,archive)==amount,"capture truncated");
      require(memcmp(buffer,p,amount)==0,"capture whole-byte mismatch");
      p+=amount;count-=amount;
    }
  }
}
void close_archive() {
  if(!archive)return;
  if(!writing)require(fgetc(archive)==EOF && !ferror(archive),"capture trailing/read error");
  FILE *f=archive;archive=nullptr;require(fclose(f)==0,"capture close");
}
void scan_coordinates(const void *data) {
  size_t next=0;
#define SCAN(T) {const T *p=static_cast<const T*>(data);for(size_t i=0;i<n;++i) { \
    bool one=next<ones.size() && ones[next]==i; \
    require(p[i]==T(one?1:0),"independent coordinate/typed-bit mismatch"); \
    if(one)++next;}}
  if(width==4)SCAN(int)
  else if(width==2)SCAN(short)
  else SCAN(char)
#undef SCAN
  require(next==ones.size(),"missing captured one coordinate");
}
}

void audit_initialize() {
  static_assert(sizeof(int)==4 && sizeof(short)==2 && CHAR_BIT==8,"source ABI");
  static_assert(RAND_MAX==2147483647 && std::numeric_limits<float>::is_iec559 &&
                std::numeric_limits<float>::digits==24,"source FP32/glibc contract");
  require(std::fegetround()==FE_TONEAREST,"source default nearest-even mode required");
  unsigned word=1;require(*reinterpret_cast<unsigned char*>(&word)==1,"capture ABI little endian");
  uint32_t r[344];r[0]=19937;
  for(int i=1;i<31;++i)r[i]=uint32_t((uint64_t(16807)*r[i-1])%2147483647);
  for(int i=31;i<34;++i)r[i]=r[i-31];
  for(int i=34;i<344;++i)r[i]=r[i-31]+r[i-3];
  for(int i=0;i<31;++i)rng_state[i]=r[313+i];
  rng_pos=0;draw_total=0;case_id=0;stage_seen=3;base_n=0;ones.clear();
}
void audit_begin(size_t length,int bytes_per_word,int packet,int repeat) {
  require(case_id<15 && stage_seen==3 && archive==nullptr,"case/stage order");
  static const int widths[]={4,2,1},vectors[]={1,2,4,8,16};
  require(bytes_per_word==widths[case_id/5] && packet==vectors[case_id%5],"type/packet schedule");
  if(case_id==0)base_n=length;
  require(length==base_n*size_t(1u<<(case_id/5)),"original shape ratios");
  n=length;width=bytes_per_word;vec=packet;repetitions=repeat;
  seen=0;stage_seen=0;ones.clear();draw_start=draw_total;
}
void audit_draw(int draw,const void *actual,size_t index) {
  require(index==seen && index<n,"actual RNG draw order/count");
  require(draw>=0 && uint32_t(draw)==next_rng(),"actual glibc RNG draw mismatch");
  // FP32(RAND_MAX)=2^31. Nearest-even conversion rounds raw>=2^31-64 to
  // 2^31; every smaller raw produces a quotient<1. Integer truncation ->0/1.
  unsigned expected=uint32_t(draw)>=2147483584u?1u:0u;
  unsigned bits=0;memcpy(&bits,actual,size_t(width));
  require(bits==expected,"actual typed FP32/RNE/narrowing mismatch");
  if(bits) {
    require(ones.size()<2000000,"lossless coordinate evidence budget exceeded");
    ones.push_back(uint64_t(index)); // ACTUAL inspected typed input, not regenerated
  }
  ++seen;++draw_total;
}
void source_cpu_copy(const void *in,void *ref,size_t count,int w) {
  // Separate literal source CPU loop; never called as production packet kernel.
#define COPY(T) {const T *a=static_cast<const T*>(in);T *b=static_cast<T*>(ref);for(size_t i=0;i<count;++i)b[i]=a[i];}
  if(w==4)COPY(int) else if(w==2)COPY(short) else COPY(char)
#undef COPY
}
void audit_inputs(const void *host,const void *device,const void *ref) {
  require(seen==n,"missing actual source RNG inputs");
  size_t size=n*size_t(width);
  require(memcmp(host,device,size)==0,"full host/device input copy");
  require(memcmp(host,ref,size)==0,"full original source CPU copy");
  scan_coordinates(device);scan_coordinates(ref);
  const char *dir=getenv("THREADCPY_CAPTURE_DIR");
  if(dir && *dir) {
    require(dir[0]=='/',"capture directory must be absolute");
    char name[64];snprintf(name,sizeof(name),"/case-%02d.bin",case_id);
    std::string path=std::string(dir)+name;
    archive=fopen(path.c_str(),"rb");writing=false;
    if(!archive) {require(errno==ENOENT,"capture open read");archive=fopen(path.c_str(),"wbx");writing=true;}
    require(archive!=nullptr,"capture exclusive open");
    uint64_t header[]={0x5448524541444350ULL,1,uint64_t(case_id),uint64_t(n),uint64_t(width),
      uint64_t(vec),uint64_t(repetitions),100,draw_start,draw_total,uint64_t(ones.size()),0,1};
    bytes(header,sizeof(header));bytes(ones.data(),ones.size()*8);
  }
  printf("THREADCPY_INPUT case=%d n=%zu width=%d vec=%d actual_draws=%zu cumulative_draws=%llu actual_ones=%zu RNG_RNE_allwords_exact=1\n",
    case_id,n,width,vec,seen,(unsigned long long)draw_total,ones.size());fflush(stdout);
}
void audit_stage(const void *host_input,const void *device_input,const void *device_output,
                 const void *host_output,const void *ref,int stage) {
  require(stage==stage_seen && stage<3,"stage ordering");
  const size_t size=n*size_t(width);
  require(memcmp(host_input,device_input,size)==0,"input changed by kernel");
  require(memcmp(device_output,host_output,size)==0,"full device/host output copy");
  require(memcmp(host_output,ref,size)==0,"full output/original CPU mismatch");
  require(memcmp(host_output,host_input,size)==0,"source memcmp failure");
  scan_coordinates(host_output); // inspect EVERY actual word before evidence alias
  KernelCalls c=kernel_calls();
  uint64_t expected_base=stage?uint64_t(repetitions):0;
  uint64_t expected_packet=100+(stage==2?uint64_t(repetitions):0);
  require(c.base==expected_base && c.packet==expected_packet,"physical kernel call count");
  uint64_t record[]={0x5354414745414c49ULL,uint64_t(stage),uint64_t(n),uint64_t(width),
    c.base,c.packet,uint64_t(ones.size()),uint64_t(size)};
  bytes(record,sizeof(record)); // lossless alias only after whole-byte+bit equality
  printf("THREADCPY_STAGE case=%d stage=%d actual_words=%zu base_calls=%llu packet_calls=%llu source_CPU_bytes=%zu coordinate_bits_exact=1\n",
    case_id,stage,n,(unsigned long long)c.base,(unsigned long long)c.packet,size);fflush(stdout);
  ++stage_seen;
  if(stage==2) {close_archive();++case_id;}
}
