#include "../kernels.h"
#include <math.h>
#include "../reference.h"
#include "models.h"
#include <vector>
#include <limits>

static uint64_t comparisons=0,events=0,analyticChecks=0,frames=0;
static void fixture(int per,int items,int steps) {
  size_t count=static_cast<size_t>(per)*items;
  Rng rng(per*19+items);
  std::vector<float> encode(items),bias(per),gain(per),v(count+2,-1234),r(count+2,-1234),spikes(count+2,-1234);
  for(float &x:encode) x=unit(rng.next());
  for(int i=0;i<per;++i) { bias[i]=unit(rng.next()); gain[i]=0.5f+unit(rng.next()); }
  for(size_t i=0;i<count;++i) { v[i+1]=1+unit(rng.next()); r[i+1]=(rng.next()%5)/10.f; }
  std::vector<float> cv(v.begin()+1,v.end()-1),cr(r.begin()+1,r.end()-1),cs(count);
  std::vector<State32> model(count);
  for(size_t i=0;i<count;++i) model[i]={v[i+1],r[i+1],0};
  Prescribed32 prescribed(0.1f,10,2);
  for(int t=0;t<steps;++t) {
    test(count,per,0.1f,encode.data(),v.data()+1,r.data()+1,10,2,bias.data(),gain.data(),spikes.data()+1);
    reference(count,per,0.1f,encode.data(),cv.data(),cr.data(),10,2,bias.data(),gain.data(),cs.data());
    require(v.front()==-1234 && v.back()==-1234 && r.front()==-1234 && r.back()==-1234 &&
            spikes.front()==-1234 && spikes.back()==-1234,"all state canaries/tails");
    for(size_t i=0;i<count;++i) {
      float current=prescribed.current(bias[i%per],gain[i%per],encode[i/per]);
      model[i]=prescribed.advance(model[i],current);
      require(bits(v[i+1])==bits(cv[i]) && bits(r[i+1])==bits(cr[i]) && bits(spikes[i+1])==bits(cs[i]),"all original CPU states every fixture step");
      require(bits(v[i+1])==bits(model[i].v) && bits(r[i+1])==bits(model[i].r) && bits(spikes[i+1])==bits(model[i].spike),"all explicitly rounded prescribed states/events");
      require(v[i+1]>=0 && v[i+1]<=1 && (spikes[i+1]==0 || spikes[i+1]==10),"reset/threshold/amplitude invariants");
      comparisons+=6; events+=spikes[i+1]!=0;
    }
    ++frames;
  }
}

int main() {
  require(sizeof(float)==4 && std::numeric_limits<float>::is_iec559 && RAND_MAX==2147483647,"pinned source IEEE/glibc contract");
  srand(123); Rng rng(123);
  for(int i=0;i<660032;++i) {
    unsigned raw=rand(); require(raw==rng.next(),"all standard raw RNG draws");
    require(bits(unit(raw))==bits(raw/static_cast<float>(RAND_MAX)),"independent RNG conversion bits");
  }
  for(int per:{1,2,7,255,256,257}) for(int items:{1,3}) fixture(per,items,131);
  fixture(17,3,30000); // complete physical step count on controlled fixture
  // True analytic nonfiring recurrence, no reference/production in the oracle.
  float e=1,b=0.5f,g=0,v=0,r=0,s=0;
  long double u=0x1p-24L;
  for(int t=1;t<=1024;++t) {
    test(1,1,0.1f,&e,&v,&r,10,2,&b,&g,&s);
    long double expected=0.5L*(1-std::exp(-static_cast<long double>(t)*0.1f/10));
    // Derived stable-contraction bound: local rounding + rounded coefficient,
    // amplified by geometric sum <=1/(1-exp(-h/tau)), not a new native tolerance.
    long double bound=16*u/(1-std::exp(-0.1L/10));
    require(std::fabs(v-expected)<=bound && s==0,"analytic exponential relaxation and no events"); ++analyticChecks;
  }
  // Exact equilibrium and strict threshold. At equality1, no spike.
  for(float initial:{0.f,0.5f,1.f}) {
    v=initial; r=0; b=initial;
    test(1,1,0.1f,&e,&v,&r,10,2,&b,&g,&s);
    require(v==initial && s==0,"fixed point and strict greater-than threshold"); ++analyticChecks;
  }
  // Independent event sequence for controlled supra-threshold drive; compare
  // every branch and interpolated refractory time when safely resolved.
  RealModel real(0.1f,10,2); RealState state{0,0,false}; v=0;r=0;b=2;
  long double maxControlledV=0,maxControlledR=0;
  for(int t=0;t<2000;++t) {
    state=real.advance(state,2);
    test(1,1,0.1f,&e,&v,&r,10,2,&b,&g,&s);
    require((s!=0)==state.spike,"analytic controlled event sequence");
    maxControlledV=std::max(maxControlledV,std::fabs(v-state.v));
    maxControlledR=std::max(maxControlledR,std::fabs(r-state.r));
    ++analyticChecks;
  }
  // Fully blocked and fractional refractory gates, no artificial clock clamp.
  for(float clock:{0.f,0.1f,0.15f,0.2f,0.3f,-10.f}) {
    v=0.5f;r=clock;b=0.5f;
    test(1,1,0.1f,&e,&v,&r,10,2,&b,&g,&s);
    long double gate=std::max(0.0L,std::min(1.0L,2-static_cast<long double>(clock)/0.1f));
    require(std::fabs(v-0.5L*gate)<4*u && s==0,"piecewise refractory gate analytic fixture"); ++analyticChecks;
  }
  // Preserve known source singularity: initial supra-threshold equilibrium has
  // dV=0 and refractory interpolation divides by zero, no epsilon repair.
  v=2;r=0;b=2;
  test(1,1,0.1f,&e,&v,&r,10,2,&b,&g,&s);
  require(v==0 && s==10 && std::isinf(r),"source dV0 singularity classification");
  // Source fmin/fmax and original CPU ternary differ on NaN refractory inputs;
  // characterize rather than pretending that invalid-domain parity holds.
  v=0.5f;r=std::numeric_limits<float>::quiet_NaN();b=0.5f;
  float cv=v,cr=r,cs;
  test(1,1,0.1f,&e,&v,&r,10,2,&b,&g,&s);
  reference(1,1,0.1f,&e,&cv,&cr,10,2,&b,&g,&cs);
  require(std::isfinite(v) && std::isnan(cv),"document source clamp NaN-domain difference");
  printf("Source/prescribed32 + independent analytic fixtures PASS frames=%llu comparisons=%llu observed_fixture_events=%llu analytic_checks=%llu RNG_draws=660032\n",
         static_cast<unsigned long long>(frames),static_cast<unsigned long long>(comparisons),
         static_cast<unsigned long long>(events),static_cast<unsigned long long>(analyticChecks));
  printf("Controlled true-math state errors (reported, native tolerance unchanged): voltage=%.12Lg reftime=%.12Lg\n",maxControlledV,maxControlledR);
}
