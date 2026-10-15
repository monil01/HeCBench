#include "kernel.h"
#include "reference.h"
#include "common.h"
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <climits>
#include <vector>

static unsigned long long checks=0,ideal_faults=0;
static long double max_abs=0,max_ratio=0;
static bool check(bool ok,const char* label) {
  ++checks;
  if(!ok) fprintf(stderr,"FAIL %s check=%llu\n",label,checks);
  return ok;
}
static uint32_t bits(float x) {uint32_t u;memcpy(&u,&x,4);return u;}
// Independent glibc TYPE3 additive-feedback RNG, not production rand().
struct SourceRng {
  uint32_t state[31];unsigned f=3,r=0;
  SourceRng() {
    state[0]=1; // glibc srand(0) maps zero to one.
    for(int i=1;i<31;++i) state[i]=(uint64_t(state[i-1])*16807)%2147483647;
    for(int i=0;i<310;++i) next();
  }
  uint32_t next() {
    uint32_t s=state[f]+state[r];state[f]=s;
    f=(f+1)%31;r=(r+1)%31;return s>>1;
  }
};
static uint32_t integer_float_bits(uint32_t x) {
  if(!x) return 0;
  uint32_t t=x;unsigned e=0;while(t>>=1) ++e;
  uint32_t m;
  if(e<=23) m=x<<(23-e);
  else {
    unsigned shift=e-23;uint32_t q=x>>shift;
    uint32_t rem=x&((1u<<shift)-1),half=1u<<(shift-1);
    m=q+(rem>half || (rem==half && (q&1)));
    if(m==(1u<<24)) {m>>=1;++e;}
  }
  return ((e+127)<<23)|(m&0x7fffff);
}
static float rng_float(uint32_t r) {
  if(!r) return -1.f;
  uint32_t b=integer_float_bits(r);
  uint32_t mantissa=(b&0x7fffff)|0x800000;
  // rand()/float(RAND_MAX)*2-1 has power-of-two denominator2^31;
  // conversion of rand integer rounds FIRST, scale is exact, subtraction rounds.
  long double exact=std::ldexp(static_cast<long double>(mantissa),int(b>>23)-127-23-30)-1.L;
  return static_cast<float>(exact);
}
static bool rng_fields(const float* x,size_t count,const float* g,size_t h) {
  if(!check(RAND_MAX==2147483647,"source libc RAND_MAX provenance")) return false;
  SourceRng rng;
  for(size_t i=0;i<count;++i)
    if(!check(bits(x[i])==bits(rng_float(rng.next())),"every actual input RNG+rounding bit")) return false;
  for(size_t i=0;i<h;++i)
    if(!check(bits(g[i])==bits(rng_float(rng.next())),"every actual gamma RNG order+rounding bit")) return false;
  return true;
}
static bool ideal(const float* x,const float* g,const float* got,int n,int h) {
  bool ok=true;
  for(int row=0;row<n;++row) {
    // Compensated long-double meansquare: independent of source FP32 left fold.
    long double sum=0,correction=0;
    for(int j=0;j<h;++j) {
      long double a=x[size_t(row)*h+j];
      long double y=a*a-correction,t=sum+y;
      correction=(t-sum)-y;sum=t;
    }
    long double mean=sum/h;
    long double gain=1/std::sqrt(mean+static_cast<long double>(1e-5f));
    if(!check(std::isfinite(gain) && gain>0,"independent finite mean/gain")) return false;
    long double energy=0,target_energy=0,energy_bound=0;
    for(int j=0;j<h;++j) {
      size_t pos=size_t(row)*h+j;
      long double expected=static_cast<long double>(x[pos])*gain*g[j];
      long double diff=std::fabs(static_cast<long double>(got[pos])-expected);
      // Exact same source tolerance formula, with ideal as reference. No widening.
      float tol=static_cast<float>(static_cast<long double>(1e-5f)+std::fabs(expected)*FLT_EPSILON);
      if(diff>max_abs) max_abs=diff;
      if(diff/tol>max_ratio) max_ratio=diff/tol;
      ++checks;
      if(!std::isfinite(got[pos]) || diff>tol) {
        if(ideal_faults<10) fprintf(stderr,"Ideal mismatch row=%d col=%d got=%.9g ideal=%.15Lg diff=%.9Lg tol=%.9g\n",row,j,got[pos],expected,diff,tol);
        ++ideal_faults;ok=false;
      }
      energy+=static_cast<long double>(got[pos])*got[pos];
      target_energy+=expected*expected;
      energy_bound+=2*std::fabs(expected)*tol+static_cast<long double>(tol)*tol;
    }
    // Gain/energy identity bounded by the unchanged individual output criterion.
    if(!check(std::isfinite(energy) && std::fabs(energy-target_energy)<=energy_bound,
              "independent affine gain/energy identity")) ok=false;
  }
  return ok;
}
static bool actual_shape(int n,int h) {
  srand(0);size_t count=size_t(n)*h;
  float* x=make_random_float(count);float* g=make_random_float(h);
  float* ref=static_cast<float*>(malloc(count*4));float* got=static_cast<float*>(malloc(count*4));
  if(!x || !g || !ref || !got) {free(x);free(g);free(ref);free(got);return false;}
  bool ok=rng_fields(x,count,g,h);
  rmsnorm_forward_cpu(ref,x,g,n,h);
  for(int family=1;family<=2;++family) for(int block: {32,64,128,256,512,1024}) {
    if(family==1) rmsnorm_forward_kernel(x,g,got,n,h,1e-5f,block);
    else rmsnorm_forward_kernel2(x,g,got,n,h,1e-5f,block);
    if(!check(!memcmp(got,ref,count*4),"full actual output EXACT literal CPU helper")) ok=false;
    if(!ideal(x,g,got,n,h)) ok=false;
    printf("Full-shape bounded actual N=%d H=%d family=%d block=%d source/math %s\n",n,h,family,block,ok?"PASS":"FAIL");fflush(stdout);
  }
  free(x);free(g);free(ref);free(got);return ok;
}
static bool fixtures() {
  SourceRng r;
  const uint32_t known[]={1804289383,846930886,1681692777,1714636915,1957747793};
  srand(0);
  for(uint32_t v:known) if(!check(r.next()==v && uint32_t(rand())==v,"seed0 known RNG fixture")) return false;
  for(uint32_t v:{0u,1u,16777215u,16777216u,16777217u,1073741823u,1073741824u,2147483647u})
    if(!check(bits(rng_float(v))==bits(v/(float)RAND_MAX*2.f-1.f),"known RNG rounding boundaries")) return false;
  bool ok=true;
  for(int n: {1,3}) for(int h:{1,3,31,32,33,127,257,1025}) {
    size_t count=size_t(n)*h;
    std::vector<float> x(count),g(h),got(count),ref(count);
    for(int mode=0;mode<5;++mode) {
      for(size_t i=0;i<count;++i) x[i]=mode==0?0.f:mode==1?2.f:mode==2?-0.5f:
        mode==3?(i%2?-1.f:1.f):float(int(i%7)-3)/4.f;
      for(int i=0;i<h;++i) g[i]=mode<4?1.f:float(i%5-2);
      rmsnorm_forward_cpu(ref.data(),x.data(),g.data(),n,h);
      for(int family=1;family<=2;++family) for(int block:{32,64,128,256,512,1024}) {
        if(family==1) rmsnorm_forward_kernel(x.data(),g.data(),got.data(),n,h,1e-5f,block);
        else rmsnorm_forward_kernel2(x.data(),g.data(),got.data(),n,h,1e-5f,block);
        if(!check(!memcmp(got.data(),ref.data(),count*4),"known/constant/zero/gamma source field")) ok=false;
        if(!ideal(x.data(),g.data(),got.data(),n,h)) ok=false;
      }
    }
  }
  float zero=0,one=1,nan=NAN;
  if(!check(!validate_result(&nan,&one,"expected-nonfinite-rejection",1,1e-5f),"explicit nonfinite guard")) ok=false;
  if(!check(validate_result(&zero,&zero,"zero",1,1e-5f),"zero finite validation")) ok=false;
  return ok;
}
static bool file_field(FILE* f,float* data,size_t count) {return fread(data,4,count,f)==count;}
static bool captured(const char* path) {
  FILE* f=fopen(path,"rb");
  if(!check(f!=nullptr,"actual timed capture open")) return false;
  uint32_t header[8];
  if(fread(header,4,8,f)!=8 || header[0]!=0x524d534e || header[1]!=1 ||
     !header[2] || !header[3] || !header[4] || header[5]!=12 || header[6]!=0 || header[7]!=4 ||
     header[2]>INT_MAX || header[3]>INT_MAX || uint64_t(header[2])*header[3]>SIZE_MAX/12) {fclose(f);return false;}
  int n=header[2],h=header[3];size_t count=size_t(n)*h;
  float* x=static_cast<float*>(malloc(count*4));float* g=static_cast<float*>(malloc(size_t(h)*4));
  float* ref=static_cast<float*>(malloc(count*4));float* source=static_cast<float*>(malloc(count*4));
  float* actual=static_cast<float*>(malloc(count*4));
  bool ok=x && g && ref && source && actual;
  if(ok) ok=file_field(f,x,count) && file_field(f,g,h) && file_field(f,ref,count);
  if(ok) {
    ok=rng_fields(x,count,g,h);
    rmsnorm_forward_cpu(source,x,g,n,h);
    ok=check(!memcmp(source,ref,count*4),"every captured original CPU reference word exact") && ok;
    if(!ideal(x,g,ref,n,h)) ok=false;
    for(int family=1;family<=2;++family) for(int block:{32,64,128,256,512,1024}) {
      uint32_t record[4],expected[4]={uint32_t(family),uint32_t(block),uint32_t(family==1 && block==32),uint32_t(count)};
      if(fread(record,4,4,f)!=4 || memcmp(record,expected,16)) {ok=false;break;}
      if(expected[2] && !file_field(f,actual,count)) {ok=false;break;}
      // Other logical fields were deduplicated ONLY after native actual bytecmp.
      if(!check(!memcmp(source,actual,count*4),"EVERY final timed actual field exact source")) ok=false;
      if(!ideal(x,g,actual,n,h)) ok=false;
      printf("ACTUAL FINAL TIMED N=%d H=%d repeat=%u family=%d block=%d source/math %s\n",n,h,header[4],family,block,ok?"PASS":"FAIL");fflush(stdout);
    }
    if(!check(fgetc(f)==EOF,"capture exact EOF all12 finaltimed records")) ok=false;
  }
  free(x);free(g);free(ref);free(source);free(actual);fclose(f);return ok;
}
int main(int argc,char** argv) {
  bool ok;
  if(argc==1) ok=fixtures();
  else if(argc==4 && !strcmp(argv[1],"--shape")) {
    int n=atoi(argv[2]),h=atoi(argv[3]);
    if(n<=0 || h<=0 || uint64_t(n)*h>SIZE_MAX/12) return 1;
    ok=actual_shape(n,h);
  } else if(argc==2) ok=captured(argv[1]);
  else {fprintf(stderr,"Usage: %s [actual.bin | --shape N H]\n",argv[0]);return 1;}
  printf("%s checks=%llu ideal_failures=%llu max_abs=%.12Lg max_sourcecriterion_ratio=%.12Lg\n",
    ok?"PASS":"FAIL",checks,ideal_faults,max_abs,max_ratio);
  return ok?0:2;
}
