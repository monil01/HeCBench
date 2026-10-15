#include "aggregate.h"
#include <cstdio>
#include <cstdlib>
#include <cerrno>
#include <climits>
#include <chrono>
static bool transfer(FILE* f,const void* p,std::size_t n,bool compare) {
  if(!compare)return std::fwrite(p,1,n,f)==n;
  unsigned char buffer[256];const unsigned char* input=(const unsigned char*)p;
  while(n){std::size_t k=n<sizeof(buffer)?n:sizeof(buffer);if(std::fread(buffer,1,k,f)!=k)return false;
    for(std::size_t i=0;i<k;++i)if(buffer[i]!=input[i])return false;
    n-=k;input+=k;}return true;
}
int main(int argc,char** argv) {
  if(argc!=2){std::printf("Usage: %s <repeat>\n",argv[0]);return 1;}
  errno=0;char* end;long r=std::strtol(argv[1],&end,10);
  if(errno||!*argv[1]||*end||r<1||r>INT_MAX)return 1;
  const int repeat=static_cast<int>(r),blocks=65536;
  const char* write=std::getenv("AGG_CAPTURE");const char* read=std::getenv("AGG_COMPARE");
  if(write&&read)return 2;
  if((write||read)&&std::uint64_t(repeat)*1068+1024>100000000)return 2;
  FILE* f=nullptr;bool compare=read!=nullptr;
  if(write||read){f=std::fopen(compare?read:write,compare?"rb":"wbx");if(!f)return 2;
    const std::uint64_t h[4]={UINT64_C(0x4147473030303031),(std::uint64_t)repeat,(std::uint64_t)blocks,6};
    if(!transfer(f,h,sizeof(h),compare)){std::fclose(f);return 2;}}
  bool all=true;
  for(int slots=32;slots>=1;slots/=2) {
    // Same host/device word widths and zero initialization as the source.
    Word device[32]={},host[32]={},returned[32]={};
    if(f){std::uint32_t ds=slots;if(!transfer(f,&ds,4,compare)||!transfer(f,device,slots*4,compare)){std::fclose(f);return 2;}}
    std::int64_t elapsed=0;const auto before=warp_visits;
    for(int i=0;i<repeat;++i) {
      auto start=std::chrono::steady_clock::now();
      aggregate_kernel(device,slots,blocks,returned);
      auto stop=std::chrono::steady_clock::now();
      elapsed+=std::chrono::duration_cast<std::chrono::nanoseconds>(stop-start).count();
      if(f){std::uint32_t call=i;if(!transfer(f,&call,4,compare)||!transfer(f,device,slots*4,compare)||!transfer(f,returned,128,compare)){std::fclose(f);return 2;}}
    }
    const float seconds=static_cast<float>(elapsed*1e-9);
    std::printf("Total kernel time (%d locations): %f (s)\n",slots,seconds);
    for(int j=0;j<slots;++j)host[j]=device[j];
    const std::uint64_t wide=std::uint64_t(256/slots)*blocks*repeat;
    Word expected=static_cast<Word>(wide);bool ok=warp_visits-before==std::uint64_t(blocks)*8*repeat;
    for(int j=0;j<slots;++j)if(host[j]!=expected)ok=false;
    std::printf("%s\n",ok?"PASS":"FAIL");all=all&&ok;
    std::fprintf(stderr,"AGG_LEDGER slots=%d kernels=%d warps=%llu lane_visits=%llu wide_each=%llu word_each=%u wraps_each=%llu\n",slots,repeat,(unsigned long long)(warp_visits-before),(unsigned long long)((warp_visits-before)*32),(unsigned long long)wide,expected,(unsigned long long)(wide>>32));
  }
  if(f){if(compare&&(std::fgetc(f)!=EOF||std::ferror(f)))all=false;if(std::fclose(f)!=0)all=false;}
  return all?0:2;
}
