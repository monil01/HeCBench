// Copyright © 2020 Intel Corporation; SPDX-License-Identifier: MIT
#include "kernel.h"
#include "reference.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>
static unsigned long long checks=0,failures=0,cases=0;
static void need(bool ok,const char* what){++checks;if(!ok&&failures++<8)std::fprintf(stderr,"FAIL %s at%llu\n",what,checks);}
// Independent glibc TYPE3/Park-Miller recurrence. Signed source seeds retain
// their unsigned32 srand conversion, including the original signed-word init.
struct Rng {
  std::uint32_t s[31];int front=3,rear=0;
  explicit Rng(std::uint32_t seed){
    if(seed==0)seed=1;
    s[0]=seed;
    std::int64_t word=seed>=0x80000000U?std::int64_t(seed)-4294967296LL:seed;
    for(int i=1;i<31;++i){std::int64_t hi=word/127773,lo=word%127773;word=16807*lo-2836*hi;if(word<0)word+=2147483647;s[i]=word;}
    for(int i=0;i<310;++i)next();
  }
  std::uint32_t next(){s[front]+=s[rear];std::uint32_t x=s[front]>>1;front=(front+1)%31;rear=(rear+1)%31;return x;}
};
static void check_case(const std::vector<int>& input,int exponent){
  ++cases;int size=1<<exponent;
  std::vector<int> actual(size+2,0x13579bdf),cpu=input,math=input;
  std::copy(input.begin(),input.end(),actual.begin()+1);
  bitonic_network(actual.data()+1,exponent,size);BitonicSort(cpu.data(),exponent);
  // Standard comparison sort is TEST ONLY, not a production network shortcut.
  std::sort(math.begin(),math.end());
  need(actual.front()==0x13579bdf&&actual.back()==0x13579bdf,"output canaries");
  std::int64_t before=0,after=0;
  for(int i=0;i<size;++i){
    need(actual[i+1]==cpu[i],"literal source CPU network every element");
    need(actual[i+1]==math[i],"independent sorted permutation every element");
    before+=input[i];after+=actual[i+1];
    if(i)need(actual[i]<=actual[i+1],"nondecreasing order");
  }
  need(before==after,"signed-wide sum conservation");
}
static void fixtures(){
  // Exhaustive zero-one cases through16inputs; not a claim of enumerating
  // every binary sequence at the native33million-element network width.
  for(int power=0;power<=4;++power){int n=1<<power;std::vector<int> data(n);
    for(unsigned bits=0;bits<(1U<<n);++bits){for(int j=0;j<n;++j)data[j]=(bits>>j)&1;check_case(data,power);}
  }
  std::uint32_t random=0x12345678U;
  for(int power=0;power<=12;++power){int n=1<<power;std::vector<int> data(n);
    for(int pattern=0;pattern<8;++pattern){
      for(int j=0;j<n;++j){
        int v=0;
        if(pattern==0)v=7;
        if(pattern==1)v=j;
        if(pattern==2)v=n-j;
        if(pattern==3)v=j%2?std::numeric_limits<int>::min():std::numeric_limits<int>::max();
        if(pattern==4)v=j%7-3;
        if(pattern==5)v=j==n/2?-100:100;
        if(pattern==6){random^=random<<13;random^=random>>17;random^=random<<5;v=random<=2147483647U?int(random):-1-int(0xffffffffU-random);}
        if(pattern==7)v=std::numeric_limits<int>::min()+j;
        data[j]=v;
      }
      check_case(data,power);
    }
  }
  for(int seed:{0,1,2,-1,std::numeric_limits<int>::min(),std::numeric_limits<int>::max()}){
    Rng rng(static_cast<unsigned>(seed));std::srand(seed);
    for(int i=0;i<100000;++i)need(rng.next()==(unsigned)std::rand(),"independent glibc full signed seed range samples");
  }
  std::printf("fixtures cases=%llu exhaustivezerooneN<=16/extremeints/source+independentfullsort/RNG\n",cases);
}
static void read(FILE* f,void* p,std::size_t size){if(std::fread(p,1,size,f)!=size){std::fprintf(stderr,"Truncated bitonic capture\n");std::exit(2);}}
static int actual(const char* dir,int power,int seed){
  if(power<0||power>=30)return 2;
  unsigned n=1U<<power;
  FILE* files[3]={};
  for(unsigned phase=0;phase<3;++phase){
    char path[4096];int len=std::snprintf(path,sizeof(path),"%s/phase%u.bin",dir,phase);
    if(len<0||std::size_t(len)>=sizeof(path))return 2;
    files[phase]=std::fopen(path,"rb");if(!files[phase]){std::perror(path);return 2;}
    std::uint32_t h[6],want[6]={0x42545331,1,(unsigned)power,(unsigned)seed,phase,n};
    read(files[phase],h,sizeof h);need(std::memcmp(h,want,sizeof h)==0,"exact exponent/SEED/phase/size header");
  }
  if(failures){for(FILE* f:files)std::fclose(f);return 2;}
  const unsigned chunk=16384;std::vector<int> input(chunk),production(chunk),source(chunk);
  std::uint64_t frequency[1000]={};Rng rng(static_cast<unsigned>(seed));
  for(unsigned offset=0;offset<n;){unsigned count=std::min(chunk,n-offset);read(files[0],input.data(),count*4);
    for(unsigned j=0;j<count;++j){int value=input[j];need(value==int(rng.next()%1000),"ALL actual initial sourceRNGwords");need(value>=0&&value<1000,"native random integer domain");if(value>=0&&value<1000)++frequency[value];}
    offset+=count;
  }
  if(failures){for(FILE* f:files)std::fclose(f);return 1;}
  // Independent counting-sort CDF, unlike either original comparison network.
  // Every actual input and both final arrays are scanned, not fingerprint-only.
  unsigned value=0;std::uint64_t remaining=frequency[0],total=0;
  for(auto c:frequency)total+=c;
  need(total==n,"exact fullinput frequency conservation");
  for(unsigned offset=0;offset<n;){unsigned count=std::min(chunk,n-offset);
    read(files[1],production.data(),count*4);read(files[2],source.data(),count*4);
    for(unsigned j=0;j<count;++j){
      while(!remaining&&value<999)remaining=frequency[++value];
      need(remaining>0,"mathematical sorted CDF has remaining source occurrence");
      need(production[j]==int(value),"ALL actual production output exact independent integer frequency CDF");
      need(source[j]==int(value),"ALL actual literal source CPU output exact independent integer frequency CDF");
      need(production[j]==source[j],"ALL actual production/source outputbits exact");
      --remaining;
    }
    offset+=count;
  }
  need(value<1000&&remaining==0,"final frequency count exhausted");
  for(FILE* f:files){need(std::fgetc(f)==EOF&&!std::ferror(f),"exact capturelength");need(std::fclose(f)==0,"captureclose");}
  std::printf("full exponent=%d SEED=%d size=%u fields=%llu stages=%u (one network, not repetitions)\n",power,seed,n,3ULL*n,unsigned(power*(power+1)/2));
  return 0;
}
int main(int argc,char** argv){
  if(argc==1)fixtures();
  else if(argc==5&&std::strcmp(argv[1],"--check-dir")==0){if(actual(argv[2],std::atoi(argv[3]),std::atoi(argv[4])))return 2;}
  else if(argc==2&&std::strcmp(argv[1],"--bad-geometry")==0){int x=0;bitonic_network(&x,30,1);return 2;}
  else return 2;
  std::printf("%s exactintegerchecks=%llu failures=%llu\n",failures?"FAIL":"PASS",checks,failures);return failures?1:0;
}
