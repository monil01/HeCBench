// Host test harness; inherited source templates are included, not reauthored.
#define main adam_benchmark_main
#include "../main.cpp"
#undef main
#include <vector>
#include <algorithm>
#include <stdint.h>

static void need(bool ok,const char *why) {
  if(!ok){fprintf(stderr,"FAIL: %s\n",why);exit(1);}
}
struct Frame {unsigned n,steps,reps;std::vector<float> field[5];};
static Frame read_state(const char *dir,unsigned phase,unsigned n,unsigned steps,unsigned reps) {
  char path[4096];need(snprintf(path,sizeof path,"%s/state-%u.bin",dir,phase)<(int)sizeof path,"path");
  FILE *f=fopen(path,"rb");need(f,"open snapshot");
  uint32_t h[7],expected[7]={0x41444131,1,phase,n,steps,reps,0};
  need(fread(h,sizeof h,1,f)==1 && memcmp(h,expected,sizeof h)==0,"snapshot header");
  Frame data;data.n=n;data.steps=steps;data.reps=reps;
  for(int k=0;k<5;++k){data.field[k].resize(n);need(fread(data.field[k].data(),sizeof(float),n,f)==n,"snapshot payload");}
  need(fgetc(f)==EOF && !ferror(f),"no snapshot trailing bytes");need(fclose(f)==0,"snapshot close");return data;
}
static void exact(const std::vector<float> &a,const std::vector<float> &b,const char *why) {
  need(a.size()==b.size() && memcmp(a.data(),b.data(),a.size()*sizeof(float))==0,why);
}
// Independent MT19937 implementation using the specified 624-word recurrence,
// tempering and a one-raw-draw float canonical conversion. No std RNG calls.
struct Mt {
  uint32_t word[624];unsigned index=624,draws=0;
  Mt(){word[0]=19937;for(unsigned i=1;i<624;++i)word[i]=1812433253u*(word[i-1]^(word[i-1]>>30))+i;}
  uint32_t next() {
    if(index==624) {
      for(unsigned i=0;i<624;++i) {
        uint32_t joined=(word[i]&0x80000000u)|(word[(i+1)%624]&0x7fffffffu);
        word[i]=word[(i+397)%624]^(joined>>1)^((joined&1)?0x9908b0dfu:0);
      }
      index=0;
    }
    uint32_t v=word[index++];++draws;
    v^=v>>11;v^=(v<<7)&0x9d2c5680u;v^=(v<<15)&0xefc60000u;v^=v>>18;return v;
  }
  float draw(){float f=(float)next()/4294967296.0f;return f>=1?nextafterf(1,0):f;}
};
static Frame input(unsigned n,unsigned steps,unsigned reps) {
  Frame f;f.n=n;f.steps=steps;f.reps=reps;for(int k=0;k<5;++k)f.field[k].resize(n);
  Mt rng;for(unsigned j=0;j<n;++j){for(int k=0;k<4;++k)f.field[k][j]=rng.draw();f.field[4][j]=f.field[3][j];}
  need(rng.draws==4*n,"RNG exactly four draws per coordinate");return f;
}

struct Errors {long double p=0,m=0,v=0;};
// Genuinely separate mathematical oracle. Constant-gradient moments use the
// closed-form affine recurrence. Parameter uses a geometric weighted forcing
// sum, NOT a second floating-point Adam implementation. Bias exponent resets
// at each source call while moments and parameter carry between calls.
static Errors independent(const Frame &initial,const Frame &actual,adamMode_t mode,
                           float eps=1e-10f,float b1=.9f,float b2=.999f,
                           float alpha=1e-3f,float decay=.5f,float scale=256.f) {
  size_t total=(size_t)initial.steps*initial.reps;
  std::vector<long double> power1(total+1),power2(total+1),bias1(initial.steps+1),bias2(initial.steps+1);
  power1[0]=power2[0]=1;
  for(size_t k=1;k<=total;++k){power1[k]=power1[k-1]*b1;power2[k]=power2[k-1]*b2;}
  for(unsigned t=1;t<=initial.steps;++t){bias1[t]=1-power1[t];bias2[t]=1-power2[t];}
  long double pole=1-(long double)alpha*decay;
  long double initial_weight=powl(pole,total);Errors err;
  for(unsigned j=0;j<initial.n;++j) {
    long double q=(long double)initial.field[2][j]/scale;
    long double weighted=0,finalm=0,finalv=0;
    size_t k=0;
    for(unsigned rep=0;rep<initial.reps;++rep)for(unsigned t=1;t<=initial.steps;++t) {
      ++k;finalm=q+((long double)initial.field[0][j]-q)*power1[k];
      finalv=q*q+((long double)initial.field[1][j]-q*q)*power2[k];
      long double denom=mode==ADAM_MODE_0?sqrtl(finalv/bias2[t]+eps):sqrtl(finalv/bias2[t])+eps;
      weighted=pole*weighted+(finalm/bias1[t])/denom;
    }
    long double expected=initial_weight*initial.field[3][j]-(long double)alpha*weighted;
    need(isfinite(expected)&&isfinite(finalm)&&isfinite(finalv),"finite independent solution");
    err.p=std::max(err.p,fabsl(actual.field[3][j]-expected));
    err.m=std::max(err.m,fabsl(actual.field[0][j]-finalm));
    err.v=std::max(err.v,fabsl(actual.field[1][j]-finalv));
  }
  need(err.p<=1e-3L && err.m<=1e-3L && err.v<=1e-3L,"independent absolute source tolerance 1e-3");return err;
}
static void fixtures() {
  for(int mode=0;mode<2;++mode) {
    // Exact binary-rational one-step fixture: mhat=vhat=1; p=2-1/8*(1+1/2).
    float p=2,m=0,v=0,g=1;
    adam<float,float>(&p,&m,&v,&g,.5f,.5f,0,1,.125f,1,1,(adamMode_t)mode,.25f);
    need(p==1.8125f && m==.5f && v==.5f,"known one-step m/v/parameter");
    // Epsilon placement differs between modes and is independently computed.
    p=2;m=v=0;
    adam<float,float>(&p,&m,&v,&g,0,0,.25f,1,.125f,1,1,(adamMode_t)mode,0);
    long double expected=2-.125L/(mode?sqrtl(1)+.25L:sqrtl(1.25L));
    need(fabsl(p-expected)<1e-6L,"epsilon placement fixture");
    Frame initial=input(17,11,3),actual=initial;
    for(unsigned rep=0;rep<initial.reps;++rep)
      adam<float,float>(actual.field[3].data(),actual.field[0].data(),actual.field[1].data(),actual.field[2].data(),
                       .9f,.999f,1e-10f,256,1e-3f,initial.steps,initial.n,(adamMode_t)mode,.5f);
    independent(initial,actual,(adamMode_t)mode);
    // Source CPU control, not the independent oracle.
    Frame control=initial;
    reference<float,float>(initial.reps,control.field[3].data(),control.field[0].data(),control.field[1].data(),
      control.field[2].data(),.9f,.999f,1e-10f,256,1e-3f,initial.steps,initial.n,(adamMode_t)mode,.5f);
    for(int k=0;k<4;++k)exact(actual.field[k],control.field[k],"fixture source CPU all fields");
  }
  // Bias time resets across calls, unlike a single global-time invocation.
  Frame reset=input(1,4,2),once=reset;float *pr=reset.field[3].data(),*mr=reset.field[0].data(),*vr=reset.field[1].data();
  for(int i=0;i<2;++i)adam<float,float>(pr,mr,vr,reset.field[2].data(),.9f,.999f,1e-10f,256,.001f,4,1,ADAM_MODE_0,.5f);
  adam<float,float>(once.field[3].data(),once.field[0].data(),once.field[1].data(),once.field[2].data(),.9f,.999f,1e-10f,256,.001f,8,1,ADAM_MODE_0,.5f);
  need(reset.field[3]!=once.field[3],"bias-time call reset is observable");
  // Zero-gradient stationary point and decay-only geometric known solution.
  for(float gradient: {0.f,-1.f,1e-20f,1e3f}) {
    float p=2,m=0,v=0,g=gradient;
    adam<float,float>(&p,&m,&v,&g,.9f,.999f,1e-10f,256,.001f,7,1,ADAM_MODE_0,.5f);
    need(isfinite(p)&&isfinite(m)&&isfinite(v)&&v>=0,"signed/tiny/large-gradient finite fixture");
    if(gradient==0)need(fabsl(p-2*powl(1-(long double).001f*.5f,7))<1e-6L,"decay-only geometric solution");
    if(gradient<0)need(p>2*powl(1-(long double).001f*.5f,7),"negative-gradient direction");
  }
  puts("{\"fixtures\":\"PASS\",\"both_modes\":true,\"source_and_independent\":true}");
}
int main(int argc,char **argv) {
  if(argc==2 && strcmp(argv[1],"--fixtures")==0){fixtures();return 0;}
  if(argc!=5){fprintf(stderr,"usage: accuracy --fixtures | state-dir n steps repeat\n");return 2;}
  unsigned n=positive_int(argv[2]),steps=positive_int(argv[3]),reps=positive_int(argv[4]);need(n&&steps&&reps,"validation args");
  Frame initial=read_state(argv[1],0,n,steps,reps),actual=read_state(argv[1],1,n,steps,reps),checked=read_state(argv[1],2,n,steps,reps);
  Frame rng=input(n,steps,reps);
  for(int k=0;k<5;++k)exact(initial.field[k],rng.field[k],"all independent RNG input bits");
  exact(initial.field[2],actual.field[2],"production gradient read-only");
  exact(initial.field[2],checked.field[2],"reference gradient read-only");
  exact(initial.field[4],actual.field[4],"host r untouched before source CPU check");
  Frame control=initial;
  // Execute the complete original source CPU helper, not the production routine.
  reference<float,float>(reps,control.field[3].data(),control.field[0].data(),control.field[1].data(),control.field[2].data(),
    .9f,.999f,1e-10f,256,.001f,steps,n,ADAM_MODE_0,.5f);
  for(int k=0;k<4;++k){exact(actual.field[k],control.field[k],"full actual source CPU m/v/g/p exact");exact(actual.field[k],checked.field[k],"native source CPU restored moments exact");}
  exact(actual.field[3],checked.field[4],"native reference r equals production p");
  for(int field=0;field<5;++field)for(float v:checked.field[field])need(isfinite(v),"all actual fields finite");
  Errors err=independent(initial,actual,ADAM_MODE_0);
  double checksum=0;for(float p:actual.field[3])checksum+=p;
  printf("{\"validation\":\"PASS\",\"n\":%u,\"steps\":%u,\"repetitions\":%u,\"physical_updates\":%llu,\"all_source_state_values\":%llu,\"rng_raw_draws\":%u,\"max_parameter_error\":%.18Lg,\"max_m_error\":%.18Lg,\"max_v_error\":%.18Lg,\"checksum_mean\":%.17g}\n",
    n,steps,reps,(unsigned long long)n*steps*reps,5ULL*n,4*n,err.p,err.m,err.v,checksum/n);
}
