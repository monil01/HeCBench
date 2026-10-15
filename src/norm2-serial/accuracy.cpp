#include "kernel.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <limits>
static unsigned long long checks=0;
static void require(bool ok,const char *msg) {
  ++checks; if(!ok) { std::fprintf(stderr,"FAIL %s check=%llu\n",msg,checks);std::exit(2); }
}
static uint32_t bits(float x) { uint32_t u;std::memcpy(&u,&x,4);return u; }
static uint64_t square_sum(uint32_t n) {
  uint64_t r=n%7;return 91ull*(n/7)+r*(r+1)*(2*r+1)/6;
}
// Exact rational midpoint proof, no sqrt implementation used for the verdict.
// Full original norms are in [2^11,2^17); half-ULP is an integer / 8192.
static void nearest(uint64_t s,float out) {
  require(std::isfinite(out) && out>=2048 && out<131072,"norm range");
  float lo=std::nextafter(out,0.0f),hi=std::nextafter(out,std::numeric_limits<float>::infinity());
  double l=(double(lo)+out)*4096.0,h=(double(hi)+out)*4096.0;
  require(l==std::floor(l) && h==std::floor(h),"exact integer midpoints");
  uint64_t a=uint64_t(l),b=uint64_t(h),scaled=s*(1ull<<26);
  require((scaled>a*a || (scaled==a*a && !(bits(out)&1))) &&
          (scaled<b*b || (scaled==b*b && !(bits(out)&1))),"exact nearest-even FP32 norm");
}
static void read(FILE *f,void *p,size_t n) {require(std::fread(p,1,n,f)==n,"capture complete");}
static void artifact(const char *path,bool standard=false) {
  FILE *f=std::fopen(path,"rb");require(f!=nullptr,"open capture");
  char magic[8];uint32_t repeat,first,last;
  read(f,magic,8);read(f,&repeat,4);read(f,&first,4);read(f,&last,4);
  require(!std::memcmp(magic,"NORM2A01",8),"magic");
  require(repeat>0 && repeat<=100000 && first>0 && first<=last && last<=536870912,"header limits");
  if(standard) require(repeat==100 && first==524288 && last==536870912,"FULL original standard contract");
  unsigned shapes=0;uint64_t cells=0;long double max_real_error=0;
  for(uint32_t expected=first;expected<=last;expected*=2) {
    uint32_t n;double gold;read(f,&n,4);read(f,&gold,8);require(n==expected,"shape sequence");
    // Independently replay the original CPU FP32-square/FP64 sum from ALL actual decoded words.
    double cpu=0;unsigned char buffer[65536];
    for(uint32_t base=0;base<n;) {
      uint32_t count=n-base<65536?n-base:65536;read(f,buffer,count);
      for(uint32_t j=0;j<count;j++) {
        require(buffer[j]==(base+j+1)%7,"all actual input words/source pattern");
        float x=float(buffer[j]);float t=x*x;cpu+=t;
      }
      base+=count;
    }
    const uint64_t exact=square_sum(n);
    require(cpu==double(exact),"all-input source CPU vs exact class formula");
    require(gold==std::sqrt(cpu),"source CPU gold");
    for(uint32_t j=0;j<repeat;j++) {
      double sum;float result;read(f,&sum,8);read(f,&result,4);
      require(sum==cpu,"every actual sum source exact");
      require(sum==double(exact),"every actual sum mathematical integer exact");
      require(bits(result)==bits(float(std::sqrt(cpu))),"every result source bits");
      require(std::isfinite(result) && std::fabs(float(gold)-result)<=1e-3f,"unchanged native tolerance");
      if(first==524288) nearest(exact,result);
      else require(result==float(std::sqrt(static_cast<long double>(exact))),"bounded independent sqrt");
      long double e=std::fabs(static_cast<long double>(result)-std::sqrt(static_cast<long double>(exact)));
      if(e>max_real_error)max_real_error=e;
    }
    cells+=n;++shapes;
  }
  require(std::fgetc(f)==EOF && !std::ferror(f),"no trailing data");require(!std::fclose(f),"close");
  std::printf("PASS all actual fields shapes=%u repeat=%u input_words=%llu checks=%llu max_real_rounding=%.15Lg (native compares FP32-rounded gold)\n",shapes,repeat,(unsigned long long)cells,checks,max_real_error);
}
static void fixtures() {
  for(int n=0;n<2050;n++) {
    std::vector<float> a(n);long double exact=0;
    for(int i=0;i<n;i++) {a[i]=float((i*37+13)%127-63);exact+=static_cast<long double>(a[i])*a[i];}
    double out=norm2_sum(a.data(),n);
    require(out==double(exact),"signed integer known norm");
    for(int i=0;i<n;i++)a[i]*=-2;
    require(norm2_sum(a.data(),n)==double(4*exact),"norm scaling/even symmetry");
    for(int i=0;i<n;i++)a[i]=float((i+1)%7);
    require(norm2_sum(a.data(),n)==double(square_sum(n)),"7-class tails");
  }
  for(uint32_t n=524288;n<=536870912;n*=2)nearest(square_sum(n),float(std::sqrt(static_cast<long double>(square_sum(n)))));
  float bad[]={std::numeric_limits<float>::quiet_NaN()};
  require(std::isnan(norm2_sum(bad,1)),"NaN propagation");
  float zeros[]={0,-0.0f,0};require(norm2_sum(zeros,3)==0,"zero vector");
  std::printf("PASS independent/source fixtures checks=%llu\n",checks);
}
int main(int argc,char **argv) {
  if(argc==1) {fixtures();return 0;}
  if(argc==2) {artifact(argv[1]);return 0;}
  if(argc==3 && !std::strcmp(argv[1],"--standard")) {artifact(argv[2],true);return 0;}
  return 2;
}
