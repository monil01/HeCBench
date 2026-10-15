// Test-only independent all-pairs linear operator and integer RNG/FP32 oracle.
#include "kernel.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <stdexcept>
#include <exception>
#include <algorithm>
static const int DEV=32768;
static unsigned long long checks=0,failures=0,pairs=0;
static long double maximum=0;
static void need(bool yes,const char*label){++checks;if(!yes){if(failures<12)std::fprintf(stderr,"FAIL %s\n",label);++failures;}}
static bool bits(float a,float b){return std::memcmp(&a,&b,4)==0;}
struct Rng{
  std::uint32_t state[31];int front=3,rear=0;
  Rng(){state[0]=1;for(int i=1;i<31;++i)state[i]=(16807ULL*state[i-1])%2147483647;for(int i=0;i<310;++i)next();}
  std::uint32_t next(){std::uint32_t value=state[front]+state[rear];state[front]=value;if(++front==31)front=0;if(++rear==31)rear=0;return value>>1;}
};
// Integer round-to-nearest-even of raw int to FP32, then exact divide by2^31.
static float source_fraction(std::uint32_t raw){
  if(!raw)return 0;
  int bit=31;while(!(raw&(std::uint32_t(1)<<bit)))--bit;
  std::uint64_t rounded=raw;
  if(bit>23){int shift=bit-23;std::uint32_t lo=raw&((std::uint32_t(1)<<shift)-1),high=raw>>shift,half=std::uint32_t(1)<<(shift-1);if(lo>half||(lo==half&&(high&1)))++high;rounded=std::uint64_t(high)<<shift;}
  return static_cast<float>(std::ldexp(static_cast<double>(rounded),-31));
}
struct Frame{
  std::vector<int>point;
  std::vector<float>g,b,ct,previous,q,gold,warm;
};
static void allocate(Frame&f){f.point.resize(3*DEV);f.g.resize(2*DEV);f.b.resize(2*DEV);f.ct.resize(DEV);f.previous.resize(DEV);f.q.resize(DEV);f.gold.resize(DEV);f.warm.resize(DEV);}
static void original_inputs(Frame&f){
  allocate(f);std::srand(1);
  for(int i=0;i<3*DEV;++i)f.point[i]=std::rand()%(DEV/3);
  for(int i=0;i<2*DEV;++i){f.g[i]=std::rand()/(float)RAND_MAX;f.b[i]=std::rand()/(float)RAND_MAX;}
  for(int i=0;i<DEV;++i){f.ct[i]=f.gold[i]=0;f.previous[i]=std::rand()/(float)RAND_MAX;f.q[i]=std::rand()/(float)RAND_MAX;}
}
static void rng_inputs(const Frame&f){
  Rng rng;unsigned long long draws=0;
  for(int i=0;i<3*DEV;++i){need(f.point[i]==int(rng.next()%(DEV/3)),"ALL actual point coordinates/default-seed RNG");++draws;}
  for(int i=0;i<2*DEV;++i){need(bits(f.g[i],source_fraction(rng.next())),"ALL actual gtt source float conversion/RNG");need(bits(f.b[i],source_fraction(rng.next())),"ALL actual gbartt source float conversion/RNG");draws+=2;}
  for(int i=0;i<DEV;++i){need(bits(f.previous[i],source_fraction(rng.next())),"ALL actual previous solute source float conversion/RNG");need(bits(f.q[i],source_fraction(rng.next())),"ALL actual source strengths source float conversion/RNG");draws+=2;}
  need(draws==294912,"complete actual RNG consumption");
}
static long double mathematical(const Frame&f,int i,int count,int species){
  long double solute=0,source=0;
  // Reverse order, separately accumulated terms, no source four-partial fold.
  for(int j=count-1;j>=0;--j){
    int z=std::abs(f.point[i+2*count]-f.point[j+2*count]);
    int x=std::abs(f.point[i]-f.point[j]);
    int y=std::abs(f.point[i+count]-f.point[j+count]);
    int index=z+x+y+(species-1)*DEV;
    solute+=(long double)f.g[index]*f.previous[j];
    source+=(long double)f.b[index]*f.q[j];
  }
  pairs+=count;return solute+source;
}
static void validate(const Frame&f,int count){
  unsigned long long prior=failures;
  rng_inputs(f);
  if(failures!=prior)throw std::runtime_error("captured input/RNG contract mismatch");
  std::vector<float>source(DEV,0);
  reference(f.point.data(),f.g.data(),f.b.data(),source.data(),f.previous.data(),f.q.data(),count,DEV,4,2);
  for(int i=0;i<DEV;++i){
    need(bits(f.gold[i],source[i])&&bits(f.warm[i],source[i])&&bits(f.ct[i],source[i]),"ALL actual sourceCPU/warm/final arrays exact fresh original source");
    need(std::isfinite(f.gold[i])&&std::isfinite(f.warm[i])&&std::isfinite(f.ct[i]),"all actual outputs finite");
    if(i<count){long double truth=mathematical(f,i,count,2);for(float actual:{f.gold[i],f.warm[i],f.ct[i]}){long double error=fabsl((long double)actual-truth);maximum=std::max(maximum,error);need(error<=0.1L,"ALL actual original OMP abs0.1 independent linear-pair math");}need(f.ct[i]>=0,"positive kernel/source positivity");}
    else need(f.gold[i]==0&&f.warm[i]==0&&f.ct[i]==0,"all unused source output tails remain zero");
  }
}
static void fixtures(){
  std::srand(1);Rng rng;
  const std::uint32_t known[5]={1804289383,846930886,1681692777,1714636915,1957747793};
  for(int i=0;i<100000;++i){std::uint32_t expected=rng.next(),actual=std::rand();need(actual==expected,"independent raw glibc recurrence");if(i<5)need(expected==known[i],"known seed1 words");need(bits(actual/(float)RAND_MAX,source_fraction(actual)),"independent integer FP32 rounding/quotient");}
  for(std::uint32_t x:{0u,1u,16777215u,16777216u,16777217u,16777219u,2147483646u,2147483647u})need(bits(x/(float)RAND_MAX,source_fraction(x)),"rounding ties/endpoints");
  for(int count:{1,2,7,8,15,16,17,31,32,33,63,64,65,127,129})for(int step:{1,2,4,8})for(int species:{1,2})for(int pattern=0;pattern<3;++pattern){
    Frame f;allocate(f);
    for(int i=0;i<3*count;++i)f.point[i]=(i*13+i/7)%31;
    for(int i=0;i<2*DEV;++i){f.g[i]=pattern==0?1.f:float((i*5+1)%17)/16;f.b[i]=pattern==0?2.f:float((i*7+3)%19)/16;}
    for(int i=0;i<count;++i){f.previous[i]=pattern==0?.25f:pattern==1?1.f/(i+1):0;f.q[i]=pattern==0?.5f:pattern==1?.125f/(i+1):(i==count/2?1.f:0.f);}
    std::vector<float>actual(count+2,-777),gold(count);
    reference(f.point.data(),f.g.data(),f.b.data(),gold.data(),f.previous.data(),f.q.data(),count,DEV,step,species);
    for(int repetition=0;repetition<2;++repetition){
      tissue(f.point.data(),f.g.data(),f.b.data(),actual.data()+1,f.previous.data(),f.q.data(),count,DEV,step,species);
      need(actual.front()==-777&&actual.back()==-777,"all source lane/tail/canary boundaries");
      for(int i=0;i<count;++i){need(bits(actual[i+1],gold[i]),"original canonical residue-partial source bits");long double truth=mathematical(f,i,count,species);long double error=fabsl((long double)actual[i+1]-truth);maximum=std::max(maximum,error);need(error<=0.1L,"independent complete small linear operator");if(pattern==0)need(actual[i+1]==count*1.25f,"known exact constant-field solution");if(pattern==2){int j=count/2,index=std::abs(f.point[i]-f.point[j])+std::abs(f.point[i+count]-f.point[j+count])+std::abs(f.point[i+2*count]-f.point[j+2*count])+(species-1)*DEV;need(bits(actual[i+1],f.b[index]),"single source impulse Green coefficient");}}
    }
  }
  int point=0;float one=1,out=99;tissue(&point,&one,&one,&out,&one,&one,0,1,4,1);need(out==99,"empty API no writes");
}
static void fullshape(){Frame f;original_inputs(f);tissue(f.point.data(),f.g.data(),f.b.data(),f.ct.data(),f.previous.data(),f.q.data(),DEV,DEV,4,2);f.warm=f.ct;reference(f.point.data(),f.g.data(),f.b.data(),f.gold.data(),f.previous.data(),f.q.data(),DEV,DEV,4,2);validate(f,DEV);std::printf("FULL SHAPE ONECALL TEST ONLY /not100native PASS\n");}
static void state(const char*path){
  FILE*file=std::fopen(path,"rb");if(!file)throw std::runtime_error("state open");
  std::uint64_t h[8];if(std::fread(h,sizeof(h),1,file)!=1){std::fclose(file);throw std::runtime_error("header read");}
  if(h[0]!=0x54495331||h[1]!=1||h[2]<1||h[2]>32||h[3]<1||h[3]>2147483647||h[4]!=DEV||h[5]!=4||h[6]!=2||h[7]!=8){std::fclose(file);throw std::runtime_error("invalid source contract");}
  Frame f;allocate(f);void*arrays[8]={f.point.data(),f.g.data(),f.b.data(),f.ct.data(),f.previous.data(),f.q.data(),f.gold.data(),f.warm.data()};size_t bytes[8]={393216,262144,262144,131072,131072,131072,131072,131072};bool ok=true;
  for(int i=0;i<8;++i)if(std::fread(arrays[i],1,bytes[i],file)!=bytes[i])ok=false;
  if(ok)ok=std::fgetc(file)==EOF&&!std::ferror(file);
  if(std::fclose(file)!=0)ok=false;
  if(!ok)throw std::runtime_error("truncated/trailing state");
  validate(f,h[2]*h[2]*h[2]);std::printf("ALL actual8arrays/RNG/source/warm/final dimension=%llu repeat=%llu\n",(unsigned long long)h[2],(unsigned long long)h[3]);
}
int main(int argc,char**argv)try{
  if(argc==2&&!std::strcmp(argv[1],"--fixtures"))fixtures();
  else if(argc==2&&!std::strcmp(argv[1],"--full-shape"))fullshape();
  else if(argc==3&&!std::strcmp(argv[1],"--state"))state(argv[2]);else return 2;
  std::printf("checks=%llu failures=%llu independent_pairs=%llu max_abs=%.12Lg OMPeps0.1 %s\n",checks,failures,pairs,maximum,failures?"FAIL":"PASS");return failures?1:0;
}catch(const std::exception&e){std::fprintf(stderr,"Tissue accuracy error: %s\n",e.what());return 2;}
