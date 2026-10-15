#include "filter.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include <cerrno>
#include <climits>
#include <exception>
static bool positive(const char*s,int*v){char*e;errno=0;long n=std::strtol(s,&e,10);if(errno||e==s||*e||n<1||n>INT_MAX)return false;*v=int(n);return true;}
static bool field(FILE*f,const void*p,size_t n,bool compare){
 if(!n)return true;
 if(!compare)return std::fwrite(p,1,n,f)==n;
 const unsigned char *bytes=(const unsigned char*)p;unsigned char buffer[65536];
 while(n){size_t take=n<sizeof(buffer)?n:sizeof(buffer);if(std::fread(buffer,1,take,f)!=take||std::memcmp(buffer,bytes,take))return false;n-=take;bytes+=take;}return true;
}
int main(int argc,char**argv){
 int num_elems,block_size,repeat;
 if(argc!=4||!positive(argv[1],&num_elems)||!positive(argv[2],&block_size)||!positive(argv[3],&repeat)){
  std::fprintf(stderr,"Usage: %s <number of elements> <block size> <repeat>\n",argv[0]);return 1;
 }
 const char *path=std::getenv("FILTER_CAPTURE"),*comparison=std::getenv("FILTER_COMPARE");
 if(path&&comparison)return 3;
 if(comparison)path=comparison;
 try{
  std::vector<int> input(num_elems),output(num_elems);
  for(int i=0;i<num_elems;i++)input[i]=i-num_elems/2;
  std::mt19937 g;g.seed(19937);std::shuffle(input.begin(),input.end(),g);
  int nres=0;
  auto start=std::chrono::steady_clock::now();
  for(int i=0;i<repeat;i++)nres=filter_shared(output.data(),input.data(),num_elems,block_size);
  auto end=std::chrono::steady_clock::now();
  auto time=std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
  std::printf("Average kernel execution time %lf (ms)\n",(time*1e-6)/repeat);
  if(nres<0||nres>num_elems||filter_calls()!=unsigned(repeat))return 2;
  if(nres&&std::getenv("FILTER_TEST_CORRUPT"))output[0]^=1;
  std::vector<int> h_output(num_elems);
  int h_flt_count=filter_source(h_output.data(),input.data(),num_elems);
  bool cpu_order=h_flt_count==nres&&!std::memcmp(h_output.data(),output.data(),size_t(nres)*4);
  FILE*f=path?std::fopen(path,comparison?"rb":"wbx"):nullptr;
  if(path&&!f)return 3;
  uint64_t header[6]={0x46494c5445523031ULL,unsigned(num_elems),unsigned(block_size),unsigned(repeat),unsigned(nres),filter_calls()};
  if(f&&(!field(f,header,sizeof(header),comparison)||!field(f,input.data(),size_t(num_elems)*4,comparison)||!field(f,output.data(),size_t(nres)*4,comparison)))return 3;
  // Preserve BOTH physical host sorts from the preferred OMP driver.
  std::sort(h_output.begin(),h_output.begin()+h_flt_count);
  std::sort(output.begin(),output.begin()+nres);
  bool equal=(h_flt_count==nres)&&std::equal(h_output.begin(),h_output.begin()+h_flt_count,output.begin());
  bool cpu_sorted=equal&&!std::memcmp(h_output.data(),output.data(),size_t(nres)*4);
  uint64_t footer[2]={equal&&cpu_sorted,cpu_order};
  if(f){
   if(!field(f,output.data(),size_t(nres)*4,comparison)||!field(f,footer,sizeof(footer),comparison))return 3;
   if(comparison&&(std::fgetc(f)!=EOF||std::ferror(f)))return 3;
   if(!comparison&&std::fflush(f))return 3;
   if(std::fclose(f))return 3;
  }
  std::printf("\nFilter using shared memory %s \n",equal?"PASS":"FAIL");
  std::printf("physical_calls=%llu count=%d cpu_order_bits=%d cpu_sorted_bits=%d\n",(unsigned long long)filter_calls(),nres,int(cpu_order),int(cpu_sorted));
  return equal&&cpu_order&&cpu_sorted?0:2;
 }catch(const std::exception &e){std::fprintf(stderr,"allocation/runtime: %s\n",e.what());return 2;}
}
