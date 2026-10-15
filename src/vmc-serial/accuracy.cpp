#define VMC_NO_MAIN
#include "vmc.cpp"
#include "source_cpu.h"
#include <vector>
#include <cstdint>
#include <algorithm>
#include <limits>

static unsigned long long checks=0;
static void require(bool yes,const char *what) {
  ++checks;
  if (!yes) { std::fprintf(stderr,"FAIL %s check=%llu\n",what,checks); std::exit(1); }
}
static bool near(long double a,long double b,long double tol=1e-3L) {
  return std::isfinite(a) && std::isfinite(b) && fabsl(a-b)<=tol*std::max(1.L,fabsl(b));
}
static long double wide_wave(const float *q) {
  long double aa=0,bb=0,cc=0;
  for(int k=0;k<3;++k) {
    aa+=(long double)q[k]*q[k]; bb+=(long double)q[k+3]*q[k+3];
    long double d=(long double)q[k]-q[k+3]; cc+=d*d;
  }
  return (1+sqrtl(cc)/2)*expl(-2*(sqrtl(aa)+sqrtl(bb)));
}
static uint32_t next_bits(uint32_t x) {
  return (uint32_t)(((uint64_t)26757677*x+1)%2147483648ull);
}
static void reductions() {
  const int widths[]={1,2,3,7,31,127,128,129,223,224,255,256};
  for(int threads:widths) for(int teams:{1,2,7,224}) {
    int n=threads*teams;
    std::vector<float> a(n),out(teams);
    for(int pattern=0;pattern<4;++pattern) {
      for(int i=0;i<n;++i)
        a[i]=pattern==0?1.f:pattern==1?(float)(i%17):pattern==2?(i%2?-.25f:.5f):(float)(i%37)/37.f;
      SumWithinBlocks(n,threads,a.data(),out.data());
      for(int g=0;g<teams;++g) {
        // Exact original dyadic parent graph from each leaf to lane0.
        float nodes[512]={};
        for(int t=0;t<threads;++t) nodes[t]=a[g*threads+t];
        for(int stride=128;stride;stride/=2)
          for(int t=0;t<std::min(threads,stride);++t)
            if(t+stride<threads) nodes[t]=nodes[t]+nodes[t+stride];
        require(out[g]==nodes[0],"source dyadic tree");
        long double exact=0;
        for(int t=0;t<threads;++t) exact+=a[g*threads+t];
        require(near(out[g],exact,2e-6L),"independent block sum");
      }
    }
  }
  // Actual default two-level 224x256 then1x224, including last32 leaves.
  std::vector<float>a(Npoint,1.f),b(NBLOCK);
  float total=0;
  SumWithinBlocks(Npoint,256,a.data(),b.data());
  SumWithinBlocks(NBLOCK,224,b.data(),&total);
  require(total==Npoint,"whole57344 two-stage sum");
  for(int i=0;i<Npoint;++i) a[i]=0;
  a.back()=7;
  SumWithinBlocks(Npoint,256,a.data(),b.data());
  SumWithinBlocks(NBLOCK,224,b.data(),&total);
  require(total==7,"last team last lane");
}
int main() {
  for(uint32_t seed:{0u,1u,5551212u,2147483647u,2147483648u,4294967295u}) {
    uint32_t x=seed,y=seed;
    for(int k=0;k<10000;++k) {
      y=next_bits(y); float got=LCG_random(&x);
      require(x==y,"64bit modular RNG");
      require(got==(float)y/(float)2147483648u,"source float RNG conversion");
    }
  }
  for(int n:{1,2,31,224,256,257,1025,57344}) {
    std::vector<float>a(11*(size_t)n),b(a.size());
    std::vector<unsigned int>sa(n),sb(n);
    initran(n,5551212,sa.data()); source_cpu::initran(n,5551212,sb.data());
    initialize(n,a.data(),a.data()+n,a.data()+2*n,a.data()+3*n,a.data()+4*n,a.data()+5*n,a.data()+6*n,sa.data());
    source_cpu::initialize(n,b.data(),b.data()+n,b.data()+2*n,b.data()+3*n,b.data()+4*n,b.data()+5*n,b.data()+6*n,sb.data());
    zero_stats(n,a.data()+7*n); source_cpu::zero_stats(n,b.data()+7*n);
    for(int steps:{0,1,2,7,31}) {
      propagate(n,steps,a.data(),a.data()+n,a.data()+2*n,a.data()+3*n,a.data()+4*n,a.data()+5*n,a.data()+6*n,a.data()+7*n,sa.data());
      source_cpu::propagate(n,steps,b.data(),b.data()+n,b.data()+2*n,b.data()+3*n,b.data()+4*n,b.data()+5*n,b.data()+6*n,b.data()+7*n,sb.data());
      require(sa==sb,"all final source RNG states");
      require(std::memcmp(a.data(),b.data(),a.size()*sizeof(float))==0,"all actual source fields");
      for(int i=0;i<n;++i) {
        float q[6]; for(int j=0;j<6;++j) q[j]=a[(size_t)j*n+i];
        require(near(a[6*(size_t)n+i],wide_wave(q),2e-6L),"wide actual wave");
        float r1,r2,r12;
        compute_distances(q[0],q[1],q[2],q[3],q[4],q[5],r1,r2,r12);
        require(r12<=r1+r2+2e-6f && r12+2e-6f>=fabsf(r1-r2),"triangle geometry");
        float swapped[6]={q[3],q[4],q[5],q[0],q[1],q[2]};
        require(wave_function(q[0],q[1],q[2],q[3],q[4],q[5])==
                wave_function(swapped[0],swapped[1],swapped[2],swapped[3],swapped[4],swapped[5]),"electron exchange");
        for(int j=7;j<11;++j) require(std::isfinite(a[(size_t)j*n+i]) && a[(size_t)j*n+i]>=0,"finite statistics");
      }
    }
  }
  // Seven independent LCG draws/proposal, explicit wide acceptance equation.
  for(unsigned int initial:{1u,5551212u,0xffffffffu}) {
    float q[7]={.25f,-.5f,.75f,-.75f,.5f,.25f,0};
    q[6]=wave_function(q[0],q[1],q[2],q[3],q[4],q[5]);
    unsigned int state=initial,shadow=initial;
    float stats[4]={};
    for(int k=0;k<1000;++k) {
      float proposed[6];
      for(int j=0;j<6;++j) { shadow=next_bits(shadow); float u=(float)shadow/2147483648.f; proposed[j]=q[j]+(u-.5f)*2.f; }
      shadow=next_bits(shadow); float u=(float)shadow/2147483648.f;
      long double pnew=wide_wave(proposed),pold=wide_wave(q);
      long double lhs=pnew*pnew,rhs=pold*pold*u;
      float before[6]; std::copy(q,q+6,before);
      propagate(1,1,q,q+1,q+2,q+3,q+4,q+5,q+6,stats,&state);
      require(state==shadow,"seven draws each proposal");
      bool accepted=std::memcmp(before,q,6*sizeof(float))!=0;
      if(fabsl(lhs-rhs)>1e-5L*std::max(lhs,rhs))
        require(accepted==(lhs>rhs),"independent Metropolis decision");
      for(int j=0;j<6;++j) require(q[j]==(accepted?proposed[j]:before[j]),"accepted coordinates");
      require(near(q[6],wide_wave(q),2e-6L),"accepted wave");
    }
  }
  float r1,r2,r12;
  compute_distances(3,4,0,0,0,0,r1,r2,r12);
  require(r1==5 && r2==0 && r12==5,"3-4-5 radii");
  require(wave_function(0,0,0,0,0,0)==1,"coincident origin wave");
  reductions();
  std::printf("PASS %llu RNG/source-fields/geometry/Metropolis/reduction checks\n",checks);
}
