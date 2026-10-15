#include "kernel.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
static unsigned long long checks=0,failures=0;
static void need(bool ok,const char* what) {
  ++checks;if (!ok && failures++<8) std::fprintf(stderr,"FAIL %s at%llu\n",what,checks);
}
// Independent base16 digit Hamming weights (not the source's byte256 lookup,
// parallel bitfold/multiply, clear-lowest-bit,64-step shift, or compiler builtin).
static int mathematics(unsigned long v) {
  static const int digit_weight[16]={0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4};
  int sum=0;
  do {sum+=digit_weight[v%16];v/=16;}while(v);
  return sum;
}
// Literal original CPU reference, explicitly NOT the independent oracle.
static int source_reference(unsigned long x) {
  int count;for(count=0;x;count++)x&=x-1;return count;
}
static void (*functions[6])(const unsigned long*,int*,int)={pc1,pc2,pc3,pc4,pc5,pc6};
struct RandomWords {
  std::uint32_t word[31];int front=3,rear=0;
  RandomWords(){word[0]=2;for(int k=1;k<31;++k)word[k]=std::uint64_t(16807)*word[k-1]%2147483647;for(int k=0;k<310;++k)next();}
  std::uint32_t next(){word[front]+=word[rear];std::uint32_t r=word[front]>>1;front=(front+1)%31;rear=(rear+1)%31;return r;}
  unsigned long value(){unsigned long hi=next();return (hi<<32)|next();}
};
static void fixtures() {
  std::vector<unsigned long> x;
  x.push_back(0);x.push_back(~0UL);x.push_back(0x5555555555555555UL);x.push_back(0xaaaaaaaaaaaaaaaaUL);
  for(int k=0;k<64;++k){x.push_back(1UL<<k);x.push_back(~(1UL<<k));}
  for(int shift: {0,16,32,48})for(unsigned long j=0;j<65536;++j)x.push_back(j<<shift);
  RandomWords rng;
  std::srand(2);
  for(int j=0;j<1000000;++j){unsigned a=rng.next();need(a==(unsigned)std::rand(),"independent glibc source seed2 RNG");if(j<10000)x.push_back((unsigned long)a*0x100000001UL);}
  std::vector<int> actual(x.size()+2,-7);
  std::vector<unsigned long> preserved=x;
  unsigned long long sum=0;
  for(unsigned long j=0;j<65536;++j)sum+=mathematics(j);
  need(sum==16ULL*32768,"exhaustive16-bit binomial Hamming sum");
  for(int k=0;k<6;++k){
    std::fill(actual.begin(),actual.end(),-7);
    functions[k](x.data(),actual.data()+1,int(x.size()));
    need(actual.front()==-7&&actual.back()==-7,"all algorithms output canaries");
    for(std::size_t j=0;j<x.size();++j){
      int expected=mathematics(x[j]);
      need(actual[j+1]==expected,"all algorithms independent integer population");
      need(actual[j+1]==source_reference(x[j]),"original source CPU integer agreement");
      need(expected+mathematics(~x[j])==64,"complement algebra");
    }
    need(x==preserved,"entire input immutable");
  }
  for(int n: {0,1,2,255,256,257,513})for(int k=0;k<6;++k){
    std::fill(actual.begin(),actual.end(),-7);
    functions[k](x.data(),actual.data()+1,n);
    for(int j=0;j<n;++j)need(actual[j+1]==mathematics(x[j]),"tail source math");
    need(actual[0]==-7&&actual[n+1]==-7,"tail output canaries");
  }
  std::printf("fixtures words=%zu all6algorithms source/math/bit63/all64/exhaustive16/complement/tails/RNG\n",x.size());
}
static void read(FILE* f,void* p,std::size_t size) {
  if(std::fread(p,1,size,f)!=size){std::fprintf(stderr,"Truncated popcount capture\n");std::exit(2);}
}
static int actual(const char* dir,int n,int repeat) {
  if(n<=0||repeat<=0)return 2;
  FILE* files[7]={};
  for(int k=0;k<7;++k){
    char path[4096];int len=std::snprintf(path,sizeof(path),"%s/pc%d.bin",dir,k);
    if(len<0||std::size_t(len)>=sizeof(path))return 2;
    files[k]=std::fopen(path,"rb");if(!files[k]){std::perror(path);return 2;}
    std::uint32_t h[5],want[5]={0x504f5031,1,(unsigned)n,(unsigned)repeat,(unsigned)k};
    read(files[k],h,sizeof h);need(std::memcmp(h,want,sizeof h)==0,"exact state schema/native contract");
  }
  RandomWords rng;
  const int chunk=16384;
  std::vector<unsigned long> data(chunk);
  std::vector<int> result[6];for(auto& v:result)v.resize(chunk);
  for(int offset=0;offset<n;){
    int count=std::min(chunk,n-offset);
    read(files[0],data.data(),count*sizeof(unsigned long));
    for(int k=0;k<6;++k)read(files[k+1],result[k].data(),count*sizeof(int));
    for(int j=0;j<count;++j){
      need(data[j]==rng.value(),"ALLactual2rand input words highlow order");
      int expected=mathematics(data[j]);
      need(expected==source_reference(data[j]),"full independent/source CPU agreement");
      for(int k=0;k<6;++k)need(result[k][j]==expected,"ALLactual6outputarrays exact source+independentmath");
    }
    offset+=count;
  }
  for(FILE* f:files){need(std::fgetc(f)==EOF&&!std::ferror(f),"exact capture length");need(std::fclose(f)==0,"capture close");}
  std::printf("full words=%d repetitions=%d actual_output_fields=%llu RNGdraws=%llu\n",n,repeat,6ULL*n,2ULL*n);
  return 0;
}
int main(int argc,char** argv) {
  if(argc==1)fixtures();
  else if(argc==5&&std::strcmp(argv[1],"--check-dir")==0){if(actual(argv[2],std::atoi(argv[3]),std::atoi(argv[4])))return 2;}
  else return 2;
  std::printf("%s checks=%llu failures=%llu\n",failures?"FAIL":"PASS",checks,failures);
  return failures?1:0;
}
