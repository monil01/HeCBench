// Independent exact-integer RNG, double normal/payoff mathematics, analytic
// deterministic-price fixtures and complete unchanged-source host comparison.
#define main loopback_program_main
#include "main.cpp"
#undef main
#include <vector>
#include <cinttypes>
#include <algorithm>

namespace upstream {
static unsigned team, lane;
int omp_get_team_num() { return team; }
int omp_get_thread_num() { return lane; }
// The source is read-only. Pragmas are ignored; explicit test-driver indices
// cover all original logical addresses, never constant-zero OMP stubs.
#include "../loopback-omp/kernels.cpp"
}

static unsigned oracle_taus(unsigned seed,int a,int b,int c,unsigned mask) {
  // Independently evaluate each output bit of the GF(2) transition.
  unsigned result=0;
  for(int bit=0;bit<32;++bit) {
    unsigned value=0;
    if(bit>=c && (mask & (1u<<(bit-c)))) value^=(seed>>(bit-c))&1u;
    const int shifted=bit+b;
    if(shifted<32) {
      value^=(seed>>shifted)&1u;
      if(shifted>=a) value^=(seed>>(shifted-a))&1u;
    }
    result|=value<<bit;
  }
  return result;
}
static unsigned oracle_lcg(unsigned seed) {
  return (uint64_t(seed)*1664525+1013904223)%4294967296ULL;
}
static float uniform(unsigned* state) {
  state[0]=oracle_taus(state[0],13,19,12,4294967294U);
  state[1]=oracle_taus(state[1],2,25,4,4294967288U);
  state[2]=oracle_taus(state[2],3,11,17,4294967280U);
  state[3]=oracle_lcg(state[3]);
  return float(state[0]^state[1]^state[2]^state[3])*0x1p-32f;
}
static bool close(double actual,double expected) {
  return std::isfinite(actual)&&std::isfinite(expected)&&
    std::abs(actual-expected)<=1e-3*std::max(1.0,std::abs(expected));
}
static double independent_payoff(unsigned* state,float initial_vol,float initial_eps,
    float a0,float a1,float a2,float initial_price,float mu) {
  double prices[15],price=initial_price,vol=initial_vol,eps=initial_eps,cached=0;
  for(int t=0;t<15;++t) {
    prices[t]=price;
    vol=std::sqrt(double(a0)+double(a1)*vol*vol+double(a2)*eps*eps);
    double normal;
    if(t%2) normal=cached;
    else {
      const double u1=uniform(state),u2=uniform(state);
      const double radius=std::sqrt(-2*std::log(u1)),angle=double(2.f*PI)*u2;
      normal=radius*std::sin(angle);cached=radius*std::cos(angle);
    }
    eps=std::max(-1.,std::min(1.,normal*vol));
    price*=std::exp(double(mu)+eps);
  }
  double payoff=0;for(double previous:prices) payoff+=std::max(previous-price,0.);
  return payoff;
}
static int fixtures() {
  uint64_t z=362436069,w=521288629,jsr=123456789,jcong=380116160;
  for(int i=0;i<1024;++i) {
    z=(36969*(z%65536)+(z/65536))%4294967296ULL;
    w=(18000*(w%65536)+(w/65536))%4294967296ULL;
    const uint64_t mwc=((z*65536)%4294967296ULL+w)%4294967296ULL;
    jsr^=(jsr*131072)%4294967296ULL;
    jsr^=jsr/8192;
    jsr^=(jsr*32)%4294967296ULL;
    jcong=(69069*jcong+1234567)%4294967296ULL;
    if(Kiss()!=((mwc^jcong)+jsr)%4294967296ULL) return 1;
  }
  unsigned states[4]={123456789,362436069,521288629,88675123};
  unsigned expected[4]; std::copy(states,states+4,expected);
  for(int i=0;i<10000;++i) {
    const float value=getRandomValueTauswortheUniform(states[0],states[1],states[2],states[3]);
    if(value!=uniform(expected)||!std::equal(states,states+4,expected)) return 2;
  }
  for(float u1:{.000001f,.125f,.5f,.999999f,1.f})
    for(float u2:{0.f,.125f,.25f,.5f,.75f,.999999f,1.f}) {
      float first,second; boxMuller(u1,u2,first,second);
      const double radius=std::sqrt(-2*std::log(double(u1)));
      const double angle=double(2.f*PI)*u2;
      if(!close(first,radius*std::sin(angle))||!close(second,radius*std::cos(angle))) return 3;
    }
  float cache=7;
  if(getRandomValueTausworthe(states[0],states[1],states[2],states[3],cache,1)!=7 ||
     !std::equal(states,states+4,expected)) return 4;
  for(unsigned T:{0u,1u,2u,15u}) for(unsigned lane:{0u,1u,255u})
    for(float mu:{-.4f,0.f,.25f}) {
      unsigned seed[4]={123456789,362436069,521288629,88675123};
      float path[LOOKBACK_TAUSWORTHE_NUM_THREADS*LOOKBACK_MAX_T];
      std::fill(path,path+LOOKBACK_TAUSWORTHE_NUM_THREADS*LOOKBACK_MAX_T,-99.f);
      const float payoff=tausworthe_lookback_sim(T,0,0,0,0,0,2.f,mu,
        seed[0],seed[1],seed[2],seed[3],path,lane);
      const double ratio=std::exp(double(mu));
      const double analytic=mu<0 ? 2*((1-std::pow(ratio,T))/(1-ratio)-T*std::pow(ratio,T)) : 0;
      if(!close(payoff,analytic)) return 5;
      for(unsigned t=0;t<T;++t)
        if(!close(path[t*256+lane],2*std::pow(ratio,t))) return 6;
      for(unsigned k=0;k<3840;++k)
        if(k%256!=lane && path[k]!=-99) return 7;
    }
  // Genuine stochastic double-state payoff, independent normal transformation.
  for(unsigned lane:{0u,127u,255u}) {
    unsigned seed[4]={123456789,362436069,521288629,88675123}, oracle[4];
    std::copy(seed,seed+4,oracle);
    float path[3840];
    const float actual=tausworthe_lookback_sim(15,.3f,.1f,.02f,.4f,.3f,2.f,-.02f,
      seed[0],seed[1],seed[2],seed[3],path,lane);
    double price=2,vol=.3f,eps=.1f,cached=0,prices[15];
    for(int t=0;t<15;++t) {
      prices[t]=price;
      vol=std::sqrt(double(.02f)+double(.4f)*vol*vol+double(.3f)*eps*eps);
      double normal;
      if(t%2) normal=cached;
      else {
        const double u1=uniform(oracle),u2=uniform(oracle);
        const double radius=std::sqrt(-2*std::log(u1)),angle=double(2.f*PI)*u2;
        normal=radius*std::sin(angle);cached=radius*std::cos(angle);
      }
      eps=std::max(-1.,std::min(1.,normal*vol));
      price*=std::exp(double(-.02f)+eps);
    }
    double payoff=0;for(double previous:prices) payoff+=std::max(previous-price,0.);
    if(!close(actual,payoff)||!std::equal(seed,seed+4,oracle)) return 8;
  }
  float path[3840];unsigned a=16,b=32,c=64,d=128;
  try {tausworthe_lookback_sim(16,0,0,0,0,0,1,0,a,b,c,d,path,0);return 9;}
  catch(const std::invalid_argument&) {}
  try {tausworthe_lookback_sim(15,0,0,0,0,0,1,0,a,b,c,d,path,256);return 10;}
  catch(const std::invalid_argument&) {}
  printf("PASS independent RNG/normal/phase-cache/GARCH/payoff/analytic/lane/guard fixtures\n");
  return 0;
}

int main(int argc,char** argv) {
  if(argc==1) {const int result=fixtures(); if(result) fprintf(stderr,"FAIL fixture %d\n",result);return result;}
  if(argc!=2 || std::strcmp(argv[1],"full")) return 1;
  constexpr unsigned n=LOOKBACK_NUM_PARAMETER_VALUES;
  std::vector<float> vol(n),a0(n),a1(n),a2(n),s(n),eps(n),mu(n),mean(n,NAN),variance(n,NAN);
  for(unsigned i=0;i<n;++i) {
    vol[i]=Rand();a0[i]=Rand();a1[i]=Rand();a2[i]=Rand();s[i]=Rand();eps[i]=Rand();mu[i]=Rand();
  }
  std::vector<unsigned> seeds(TAUSWORTHE_NUM_SEEDS);
  for(unsigned& seed:seeds) seed=unsigned(rand())+16;
  printf("Full accuracy: production original-shape traversal starts\n");fflush(stdout);
  tausworthe_lookback(LOOKBACK_MAX_T,seeds.data(),mean.data(),variance.data(),vol.data(),eps.data(),a0.data(),a1.data(),a2.data(),s.data(),mu.data());
  printf("Full accuracy: unchanged OMP source all-address comparison starts\n");fflush(stdout);
  std::vector<float> source_mean(n,NAN),source_variance(n,NAN);
  for(upstream::team=0;upstream::team<4096;++upstream::team)
    for(upstream::lane=0;upstream::lane<256;++upstream::lane)
      upstream::tausworthe_lookback(15,seeds.data(),source_mean.data(),source_variance.data(),vol.data(),eps.data(),a0.data(),a1.data(),a2.data(),s.data(),mu.data());
  unsigned failures=0;
  for(unsigned i=0;i<n;++i)
    if(!std::isfinite(mean[i])||!std::isfinite(variance[i])||mean[i]<0||variance[i]<0||
       mean[i]!=source_mean[i]||variance[i]!=source_variance[i]) ++failures;
  if(failures) {fprintf(stderr,"FAIL full source rows=%u\n",failures);return 1;}
  // Independent double stock trajectory plus two-pass sample variance on real
  // source input rows spanning lane/team boundaries and first/middle/last.
  for(unsigned address:{0u,1u,127u,255u,256u,257u,511u,4095u,4096u,65535u,
      262144u,524287u,524288u,786432u,1048319u,1048320u,1048574u,1048575u}) {
    unsigned state[4];for(unsigned k=0;k<4;++k) state[k]=seeds[address+k*n];
    double payoffs[512],expected=0,expected_variance=0;
    for(unsigned sample=0;sample<512;++sample) {
      payoffs[sample]=independent_payoff(state,vol[address],eps[address],a0[address],a1[address],a2[address],s[address],mu[address]);
      expected+=payoffs[sample];
    }
    expected/=512;
    for(double value:payoffs) expected_variance+=(value-expected)*(value-expected);
    expected_variance/=511;
    if(!close(mean[address],expected)||!close(variance[address],expected_variance)) {
      fprintf(stderr,"FAIL independent stock moments address=%u mean=%g/%g variance=%g/%g\n",address,mean[address],expected,variance[address],expected_variance);return 1;
    }
  }
  printf("PASS independent original-input double stock/payoff/two-pass sample variance: 18 boundary-spanning rows, all 512 paths each, tolerance=1e-3*max(1,abs(expected))\n");
  const char* output=getenv("LOOPBACK_RESULTS");
  if(output) {
    FILE* file=fopen(output,"wb");if(!file) return 1;
    bool ok=fwrite(mean.data(),sizeof(float),n,file)==n && fwrite(variance.data(),sizeof(float),n,file)==n;
    if(fclose(file)||!ok) return 1;
  }
  printf("PASS full original accuracy: %u mean/variance rows bit-identical to unchanged OMP source; 512 paths x 15 steps each\n",n);
}
