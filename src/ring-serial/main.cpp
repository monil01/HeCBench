// Read-only CUDA ring API copy sequence; serial CPU logical slots.
#include "copy.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <climits>
#include <cerrno>
#include <vector>
#include <numeric>
#include <exception>
static bool parse(const char* x,long& v){errno=0;char* end;v=std::strtol(x,&end,10);return !errno&&*x&&!*end&&v>0&&v<=INT_MAX;}
static bool exact(FILE* f,const void* data,std::size_t bytes,bool compare) {
  if(!compare)return std::fwrite(data,1,bytes,f)==bytes;
  const unsigned char* p=(const unsigned char*)data;unsigned char chunk[65536];
  while(bytes){std::size_t n=bytes<sizeof(chunk)?bytes:sizeof(chunk);if(std::fread(chunk,1,n,f)!=n||std::memcmp(chunk,p,n))return false;p+=n;bytes-=n;}return true;
}
int main(int argc,char** argv) {
  long low,high,repetitions,devices=1;
  if(argc!=4||!parse(argv[1],low)||!parse(argv[2],high)||!parse(argv[3],repetitions)||low>high) {std::fprintf(stderr,"Usage: %s <minimum copy length> <maximum copy length> <repeat>\n",argv[0]);return 1;}
  if(const char* env=std::getenv("RING_DEVICES"))if(!parse(env,devices)||devices>8)return 1;
  if(std::uint64_t(repetitions)>UINT64_MAX/(std::uint64_t(devices)*high*sizeof(int)))return 1;
  const char* capture=std::getenv("RING_CAPTURE");const char* compare=std::getenv("RING_COMPARE");
  if(capture&&compare)return 2;
  std::uint64_t cases=0,total=0;
  for(long n=low;;){++cases;total+=n;if(n>high/4)break;n*=4;}
  if((capture||compare)&&40+8*cases+4*total>500000000){std::fprintf(stderr,"capture budget exceeded\n");return 2;}
  FILE* file=nullptr;bool read=compare!=nullptr;
  if(capture||compare){file=std::fopen(read?compare:capture,read?"rb":"wbx");if(!file){std::perror("evidence");return 2;}
    const std::uint64_t header[5]={UINT64_C(0x52494e4730303031),(std::uint64_t)low,(std::uint64_t)high,(std::uint64_t)repetitions,cases};
    if(!exact(file,header,sizeof(header),read)){std::fclose(file);return 2;}}
  for(long i=0;i<devices;++i)std::printf("Device name: serial-cpu logical slot %ld\n",i);
  if(devices==1)std::printf("Warning, only one device is detected.This program is supposed to execute with multiple devices.\n");
  bool all_ok=true;
  try {
    for(long len=low;;) {
      const std::size_t bytes=std::size_t(len)*sizeof(int);
      // The original allocates distinct storage per logical device, once per size.
      std::vector<std::vector<int>> device(devices);
      for(auto& buffer:device)buffer.resize(len);
      std::vector<int> host(len);std::iota(host.begin(),host.end(),0);
      // Optional observer-only copy of ACTUAL initial host data, never production input.
      std::vector<int> observed;if(file)observed=host;
      serial_copy(device[0].data(),host.data(),bytes);
      std::memset(host.data(),0,bytes);
      for(int x:host)if(x!=0)all_ok=false;
      const std::uint64_t before=copy_calls,bytes_before=copy_bytes;
      auto start=std::chrono::steady_clock::now();
      for(int n=0;n<repetitions;++n)for(int i=0;i<devices;++i)
        serial_copy(device[(i+1)%devices].data(),device[i].data(),bytes);
      auto stop=std::chrono::steady_clock::now();
      const std::uint64_t physical=copy_calls-before,traffic=copy_bytes-bytes_before;
      if(physical!=std::uint64_t(repetitions)*devices || traffic!=physical*bytes)all_ok=false;
      auto time=std::chrono::duration_cast<std::chrono::nanoseconds>(stop-start).count();
      const float us=time*1e-3f/repetitions;
      std::printf("----------------------------------------------------------------\nCopy length = %ld\nAverage total exchange time: %f (us)\nAverage exchange time per device: %f (us)\n",len,us,us/devices);
      serial_copy(host.data(),device[0].data(),bytes);
      bool ok=true;
      for(long i=0;i<len;++i)if(host[i]!=i)ok=false;
      // Supplemental source/math assertion on every actual final device word.
      for(const auto& buffer:device)for(long i=0;i<len;++i)if(buffer[i]!=i)ok=false;
      if(file) {
        // Encode final fields as actual initial-field aliases ONLY AFTER WHOLE bit comparisons.
        if(std::memcmp(observed.data(),host.data(),bytes))ok=false;
        for(const auto& buffer:device)if(std::memcmp(observed.data(),buffer.data(),bytes))ok=false;
        const std::uint64_t size=len;
        if(!exact(file,&size,8,read)||!exact(file,observed.data(),bytes,read))ok=false;
      }
      std::fprintf(stderr,"COPY_LEDGER length=%ld slots=%ld physical=%llu byte_arguments=%llu whole_actual_words=%llu aliases_checked=%d\n",len,devices,(unsigned long long)physical,(unsigned long long)traffic,(unsigned long long)((devices+2)*std::uint64_t(len)),file?1:0);
      std::printf("%s\n",ok?"PASS":"FAIL");all_ok=all_ok&&ok;
      if(len>high/4)break;
      len*=4;
    }
  }catch(const std::exception& e){std::fprintf(stderr,"allocation/runtime: %s\n",e.what());all_ok=false;}
  if(file){if(read){if(std::fgetc(file)!=EOF||std::ferror(file))all_ok=false;}if(std::fclose(file)!=0)all_ok=false;}
  return all_ok?0:2;
}
