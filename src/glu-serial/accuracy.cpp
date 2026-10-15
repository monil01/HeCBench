#include "kernel.h"
#include "reference.h"
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <climits>
#include <random>
#include <vector>
static unsigned long long checks=0,faults=0;
static long double maxideal=0,maxstable=0;
static bool check(bool ok,const char* msg) {
  ++checks;if(!ok) fprintf(stderr,"FAIL %s check=%llu\n",msg,checks);return ok;
}
static uint32_t word(float x) {uint32_t b;memcpy(&b,&x,4);return b;}
static uint32_t rounded_integer(uint32_t x) {
  if(!x) return 0;
  uint32_t t=x;unsigned e=0;while(t>>=1) ++e;
  uint32_t m;
  if(e<=23) m=x<<(23-e);
  else {
    unsigned s=e-23;uint32_t q=x>>s,rem=x&((1u<<s)-1),half=1u<<(s-1);
    m=q+(rem>half || (rem==half && (q&1)));
    if(m==(1u<<24)) {m>>=1;++e;}
  }
  return ((e+127)<<23)|(m&0x7fffff);
}
// Independent minstd_rand0 / canonical<float> rounding, NOT source generator.
static float input_oracle(uint32_t draw) {
  uint32_t b=rounded_integer(draw-1);
  long double canonical=0;
  if(b) canonical=std::ldexp(static_cast<long double>((b&0x7fffff)|0x800000),int(b>>23)-127-23-31);
  if(canonical>=1) canonical=1.L-std::ldexp(1.L,-24);
  float product=static_cast<float>(canonical*12.L);
  return static_cast<float>(static_cast<long double>(product)-6.L);
}
static bool rng(const float* x,uint64_t count) {
  uint64_t state=123;
  for(uint64_t i=0;i<count;++i) {
    state=(state*16807)%2147483647;
    if(!check(word(x[i])==word(input_oracle(uint32_t(state))),"EVERY actual RNG/FP32-rounding input word")) {
      fprintf(stderr,"RNG index=%llu actual=%.9g\n",static_cast<unsigned long long>(i),x[i]);return false;
    }
  }
  return true;
}
static uint64_t coordinate(uint64_t output,int axis,const std::vector<int>& dims) {
  uint64_t source=0,stride=1;
  // Independent mixed-radix output coordinates mapped to source tensor coordinates.
  for(int d=int(dims.size())-1;d>=0;--d) {
    uint64_t radix=d==axis?dims[d]/2:dims[d];
    uint64_t c=output%radix;output/=radix;
    source+=c*stride;stride*=dims[d];
  }
  return source;
}
static uint64_t inverse_coordinate(uint64_t source,int axis,const std::vector<int>& dims,bool gate) {
  uint64_t output=0,stride=1;
  for(int d=int(dims.size())-1;d>=0;--d) {
    uint64_t c=source%dims[d];source/=dims[d];
    uint64_t radix=d==axis?dims[d]/2:dims[d];
    if(d==axis && gate) {
      if(c<radix) return UINT64_MAX;
      c-=radix;
    }
    if(c>=radix) return UINT64_MAX;
    output+=c*stride;stride*=radix;
  }
  return output;
}
static bool field_math(const float* x,const float* actual,int axis,std::vector<int>& dims,uint64_t nelems) {
  int m=size_to_dim(axis,dims),s=dims[axis]/2,n=size_from_dim(axis+1,dims);
  uint64_t delta=uint64_t(s)*n;
  bool ok=true;
  for(uint64_t pos=0;pos<nelems/2;++pos) {
    uint64_t first=coordinate(pos,axis,dims),second=first+delta;
    uint64_t outer=pos/(uint64_t(s)*n),j=(pos/n)%s,k=pos%n;
    uint64_t source_first=outer*(2ULL*s*n)+j*n+k;
    if(!check(first==source_first && second<nelems &&
              inverse_coordinate(first,axis,dims,false)==pos &&
              inverse_coordinate(second,axis,dims,true)==pos &&
              (first/uint64_t(n))%dims[axis]<uint64_t(s),"whole output coordinate/source index and split disjointness")) return false;
    float a=x[first],b=x[second];
    float literal=a*(1.f/(1.f+expf(-b)));
    if(!check(word(literal)==word(actual[pos]),"EVERY actual output exact literal kernel-order source expression")) return false;
    float original_cpu=a*sigmoid(b);
    long double stable=std::fabs(static_cast<long double>(original_cpu)-actual[pos]);
    if(stable>maxstable) maxstable=stable;
    if(!check(std::isfinite(actual[pos]) && std::isfinite(original_cpu) &&
              fabsf(original_cpu-actual[pos])<=1e-3f,"original stable CPU helper unchanged abs1e-3")) return false;
    // Analytically independent logistic identity, not production expf formula.
    long double gate=(1.L+std::tanh(static_cast<long double>(b)/2))/2;
    long double ideal=static_cast<long double>(a)*gate;
    long double diff=std::fabs(static_cast<long double>(actual[pos])-ideal);
    if(diff>maxideal) maxideal=diff;
    ++checks;
    if(!std::isfinite(actual[pos]) || diff>static_cast<long double>(1e-3f)) {
      if(faults<10) fprintf(stderr,"Ideal mismatch axis=%d pos=%llu got=%.9g ideal=%.15Lg\n",axis,static_cast<unsigned long long>(pos),actual[pos],ideal);
      ++faults;ok=false;
    }
    if(!check(gate>=0 && gate<=1 && std::fabs(ideal)<=std::fabs(static_cast<long double>(a)),"sigmoid gain/sign boundedness")) return false;
  }
  (void)m;return ok;
}
static bool fixtures() {
  bool ok=true;
  // Plain fixed test engine (not a template), forces source rounding endpoints.
  struct ForcedDraw {
    using result_type=uint64_t;
    uint64_t value;unsigned calls=0;
    static constexpr uint64_t min() {return 1;}
    static constexpr uint64_t max() {return 2147483646;}
    uint64_t operator()() {++calls;return value;}
  };
  for(uint32_t draw:{1u,2u,16777216u,16777217u,16777218u,1073741824u,2147483583u,2147483645u,2147483646u}) {
    ForcedDraw engine{draw};std::uniform_real_distribution<float> dist(-6.f,6.f);
    float actual=dist(engine);
    if(!check(engine.calls==1 && word(actual)==word(input_oracle(draw)),"known canonical rounding/clamp and one-draw edge")) return false;
  }
  for(int nd:{1,2,3,4}) for(int dim:{2,4,6,10}) {
    std::vector<int> dims(nd,dim);uint64_t count=size_from_dim(0,dims);
    std::vector<float> x(count),out(count/2),ref(count/2);
    std::default_random_engine engine(123);std::uniform_real_distribution<float> dist(-6.f,6.f);
    for(float& v:x) v=dist(engine);
    if(!rng(x.data(),count)) return false;
    for(int axis=0;axis<nd;++axis) {
      int m=size_to_dim(axis,dims),s=dim/2,n=size_from_dim(axis+1,dims);
      for(float& v:out) v=NAN;
      glu_kernel(m,s,n,x.data(),out.data());
      ComputeGlu(m,s,n,x.data(),ref.data());
      for(uint64_t i=0;i<count/2;++i) if(!check(std::isfinite(out[i]) && fabsf(out[i]-ref[i])<=1e-3f,"actual owned ComputeGlu complete fixture")) return false;
      if(!field_math(x.data(),out.data(),axis,dims,count)) ok=false;
    }
  }
  for(float a:{-6.f,-1.f,-0.f,0.f,1.f,6.f}) for(float b:{-100.f,-6.f,0.f,6.f,100.f}) {
    float x[2]={a,b},y;std::vector<int> dims{2};
    glu_kernel(1,1,1,x,&y);
    if(!field_math(x,&y,0,dims,2)) ok=false;
    if(b==0 && !check(y==a/2,"known zero-gate exactly half")) ok=false;
    float flip[2]={a,-b},other;glu_kernel(1,1,1,flip,&other);
    if(!check(std::fabs(static_cast<long double>(y)+other-a)<=1e-3f,"asymmetric complementary sigmoid identity")) ok=false;
  }
  const int axes[7]={2,0,1,2,0,1,2};int step=0;
  for(int input_dim=-1;input_dim<6;++input_dim) if(!check((input_dim==-1?2:input_dim%3)==axes[step++],"original seven-step axis schedule")) return false;
  return ok;
}
static bool read_field(const char* dir,const char* name,float* data,uint64_t count) {
  char path[4096];int len=snprintf(path,sizeof(path),"%s/%s",dir,name);
  if(len<0 || size_t(len)>=sizeof(path)) return false;
  FILE* f=fopen(path,"rb");if(!f) return false;
  bool ok=fread(data,4,count,f)==count && fgetc(f)==EOF;
  if(fclose(f)) ok=false;
  return ok;
}
static bool captured(const char* dir) {
  char path[4096];int len=snprintf(path,sizeof(path),"%s/contract.bin",dir);
  if(len<0 || size_t(len)>=sizeof(path)) return false;
  FILE* f=fopen(path,"rb");if(!f) return false;
  uint64_t h[8];
  if(fread(h,8,8,f)!=8 || h[0]!=0x474c5531 || h[1]!=1 || !h[2] || h[2]>64 ||
     !h[3] || h[3]>INT_MAX || !h[4] || !h[5] || h[5]>INT_MAX || h[7]!=123) {fclose(f);return false;}
  int nd=h[2],dim=h[3];std::vector<int> dims(nd,dim);
  uint64_t count=1;for(int i=0;i<nd;++i) {if(count>uint64_t(INT_MAX)/dim) {fclose(f);return false;}count*=dim;}
  if(count!=h[5] || h[6]!=(dim%2?0:3ULL*nd-2)) {fclose(f);return false;}
  float* x=(float*)malloc(count*4);float* actual=(float*)malloc((count/2+1)*4);
  bool ok=x && actual;
  if(ok) ok=read_field(dir,"input.f32",x,count) && rng(x,count);
  std::vector<unsigned char> seen(nd,0);uint64_t logical=0,unique=0;
  if(ok) for(int input_dim=-1;input_dim<3*(nd-1);++input_dim) {
    int axis=input_dim==-1?nd-1:input_dim%nd;
    if(dim%2) continue;
    uint64_t rec[7],expected[7]={uint64_t(input_dim+1),uint64_t(axis),uint64_t(!seen[axis]),
      uint64_t(size_to_dim(axis,dims)),uint64_t(dim/2),uint64_t(size_from_dim(axis+1,dims)),count/2};
    if(fread(rec,8,7,f)!=7 || !check(!memcmp(rec,expected,sizeof(rec)),"exact actual seven-axis metadata and alias certificate")) {ok=false;break;}
    if(!seen[axis]) {
      char name[64];snprintf(name,sizeof(name),"axis-%d.f32",axis);
      if(!read_field(dir,name,actual,count/2) || !field_math(x,actual,axis,dims,count)) {ok=false;break;}
      unique+=count/2;
    }
    seen[axis]=1;logical+=count/2;
    printf("ACTUAL axis=%d input_dim=%d %s repeat=%llu source/exact/LD PASS\n",axis,input_dim,rec[2]?"all unique words checked":"native every-byte alias certificate",static_cast<unsigned long long>(h[4]));fflush(stdout);
  }
  if(!check(fgetc(f)==EOF,"exact contract EOF")) ok=false;
  free(x);free(actual);fclose(f);
  printf("Actual input=%llu unique_output=%llu logical_seven_output=%llu words\n",static_cast<unsigned long long>(count),static_cast<unsigned long long>(unique),static_cast<unsigned long long>(logical));
  return ok;
}
int main(int argc,char** argv) {
  if(argc>2) {fprintf(stderr,"Usage: %s [actual-directory]\n",argv[0]);return 1;}
  bool ok=argc==1?fixtures():captured(argv[1]);
  printf("%s checks=%llu ideal_failures=%llu max_ideal_abs=%.12Lg max_stable_source_abs=%.12Lg\n",ok?"PASS":"FAIL",checks,faults,maxideal,maxstable);
  return ok?0:2;
}
