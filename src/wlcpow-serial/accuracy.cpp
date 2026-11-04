// Test-only source control, independent integer/RNG/tensor/potential mathematics.
// Never used as the production force pipeline. Source GPLv3 LICENSE retained.
#include "kernel.h"
#include "source_cpu.h"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

static uint64_t checks=0;
static void require(bool ok,const char*what){++checks;if(!ok)throw std::runtime_error(what);}
static bool bits32(float a,float b){return std::memcmp(&a,&b,4)==0;}
static bool bits64(double a,double b){return std::memcmp(&a,&b,8)==0;}
static void near(long double a,long double b,const char*what){
  require(std::isfinite(a)&&std::isfinite(b)&&fabsl(a-b)<=1e-3L*std::max(1.L,fabsl(b)),what);
}

// Independent MT recurrence and libstdc++13 distribution mapping. Integer state
// does not call std::mt19937 or any production generator/force helper.
struct IntegerMT {
  uint32_t w[624];int pos=624;uint64_t draws=0;
  IntegerMT(){w[0]=19937;for(uint32_t i=1;i<624;++i)w[i]=1812433253U*(w[i-1]^(w[i-1]>>30))+i;}
  uint32_t next(){
    if(pos==624){
      for(int i=0;i<624;++i){uint32_t y=(w[i]&0x80000000U)|(w[(i+1)%624]&0x7fffffffU);
        w[i]=w[(i+397)%624]^(y>>1)^((y&1)?0x9908b0dfU:0U);}
      pos=0;
    }
    uint32_t y=w[pos++];y^=y>>11;y^=(y<<7)&0x9d2c5680U;y^=(y<<15)&0xefc60000U;y^=y>>18;++draws;return y;
  }
  float real32(){float x=float(next())/4294967296.f;if(x>=1.f)x=std::nextafter(1.f,0.f);return x*(.9f-.1f)+.1f;}
  double real64(){double lo=next(),hi=next();double x=(lo+hi*4294967296.)/18446744073709551616.;if(x>=1.)x=std::nextafter(1.,0.);return x*(.9-.1)+.1;}
  int integer(){uint64_t p;do{p=uint64_t(next())*33;}while(uint32_t(p)<4);return p>>32;}
};
struct Draws {
  std::mt19937 g{19937};IntegerMT independent;
  std::uniform_real_distribution<float> f{.1f,.9f};
  std::uniform_real_distribution<double> d{.1,.9};std::uniform_int_distribution<int> i{0,32};
  float real32(){float a=f(g),b=independent.real32();require(bits32(a,b),"independent float input distribution");return a;}
  double real64(){double a=d(g),b=independent.real64();require(bits64(a,b),"independent double input distribution");return a;}
  int integer(){int a=i(g),b=independent.integer();require(a==b,"independent integer input distribution");return a;}
  void state(){std::ostringstream s;s<<g;std::istringstream in(s.str());uint64_t a;
    for(int k=0;k<624;++k){in>>a;require(a==independent.w[k],"independent full MT state");}
    in>>a;require(a==unsigned(independent.pos),"independent MT cursor");
    std::printf("independent MT draws=%llu state words=625 PASS\n",(unsigned long long)independent.draws);
  }
};
struct State {
  int n,padding=1;float3 period{.5f,.5f,.5f};
  std::vector<float4> c,v;std::vector<int> nb;std::vector<int2> bonds;
  std::vector<double> rest,x,y,z;std::vector<float> r0,t,mu,q,gc,gt,sc,st;
  explicit State(int count):n(count),c(n+1),v(n+1),nb(n+1),bonds(std::max(2*n+1,n+33)),
   rest(bonds.size()),x(n+1),y(n+1),z(n+1),r0(std::max(n+1,33)),t(r0.size()),mu(r0.size()),q(r0.size()),
   gc(r0.size()),gt(r0.size()),sc(r0.size()),st(r0.size()){}
  void generate(Draws &g){
    for(int j=0;j<2*n+1;++j){rest[j]=g.real64()+.001;bonds[j]={(j+1)%(n+1),g.integer()};}
    for(int j=0;j<n+1;++j){nb[j]=g.integer();c[j]={g.real32(),g.real32(),g.real32(),0};
      float a=g.real32(),b=g.real32(),d=g.real32();v[j]={a,b,d,sqrtf(a*a+b*b+d*d)};
      r0[j]=g.real32();gt[j]=g.real32();gc[j]=((g.integer()%4)+4)*gt[j];t[j]=g.real32();mu[j]=g.real32();q[j]=g.real32();
      sc[j]=sqrt(2.0*t[j]*(3.0*gc[j]-gt[j]));st[j]=2.0*sqrt(gt[j]*t[j]);
    }
  }
  void fixture(){
    for(size_t j=0;j<r0.size();++j){r0[j]=1.7f+.01f*j;t[j]=.4f;mu[j]=.7f;q[j]=.6f;gc[j]=.3f;gt[j]=.2f;sc[j]=.1f;st[j]=.1f;}
    for(int j=0;j<=n;++j){c[j]={.002f*(j%37),.003f*(j%29),.004f*(j%19),0};
      v[j]={.1f+.001f*j,.2f,.3f,.4f+.001f*j};nb[j]=j%4;}
    for(size_t j=0;j<bonds.size();++j){bonds[j]={int((j+1)%(n+1)),int(j%33)};rest[j]=.2+.001*(j%13);}
  }
  void call(bool control,int teams,int lanes){
    if(control)source_bond_wlcpowallvisc(x.data(),y.data(),z.data(),c.data(),v.data(),nb.data(),bonds.data(),rest.data(),t.data(),r0.data(),mu.data(),q.data(),gc.data(),gt.data(),sc.data(),st.data(),period,padding,n,teams,lanes);
    else bond_wlcpowallvisc(x.data(),y.data(),z.data(),c.data(),v.data(),nb.data(),bonds.data(),rest.data(),t.data(),r0.data(),mu.data(),q.data(),gc.data(),gt.data(),sc.data(),st.data(),period,padding,n,teams,lanes);
  }
};
static void exact_forces(const State&a,const State&b){
  for(int i=0;i<=a.n;++i){require(bits64(a.x[i],b.x[i]),"source force X bits");require(bits64(a.y[i],b.y[i]),"source force Y bits");require(bits64(a.z[i],b.z[i]),"source force Z bits");}
}

// Independent modular arithmetic uses wide integers and explicit residues,
// rather than the source helper or its expression tree.
static void modular_tea(int rounds,uint32_t &a,uint32_t &b){
  uint64_t aa=a,bb=b,s=0,mask=0xffffffffULL;
  for(int j=0;j<rounds;++j){s=(s+2654435769ULL)&mask;
    uint64_t h=(((bb*16+2738958700ULL)&mask)^((bb+s)&mask)^((bb/32+3355524772ULL)&mask));aa=(aa+h)&mask;
    h=(((aa*16+2911926141ULL)&mask)^((aa+s)&mask)^((aa/32+2123724318ULL)&mask));bb=(bb+h)&mask;
  }a=aa;b=bb;
}
static long double normal_math(bool pred,int u,int v){
  uint32_t a=pred?uint32_t(u):uint32_t(v),b=pred?uint32_t(v):uint32_t(u);modular_tea(4,a,b);
  int64_t signed_a=a<0x80000000U?int64_t(a):int64_t(a)-4294967296LL;
  long double radius=sqrtl(-2.L*logl((long double)b/4294967296.L));
  long double y=radius*sinl(acosl(-1.L)*(long double)signed_a/2147483648.L);
  if(std::isnan(y))return 4;
  return std::max(-4.L,std::min(4.L,y));
}
static long double displacement(float a,float b,float p){
  // Explicit source subtraction rounding, then source's SINGLE wrap (not modulo).
  float d=a-b;long double h=(long double)p/2;
  float shift=d<=-h?p:(d>=h?-p:0.f);return float(d+shift);
}
struct Vec {long double a[3]{0,0,0};};
static Vec pair_math(const State&s,int i,int edge){
  int j=s.bonds[edge].x,k=s.bonds[edge].y;long double d[3]={displacement(s.c[i].x,s.c[j].x,s.period.x),displacement(s.c[i].y,s.c[j].y,s.period.y),displacement(s.c[i].z,s.c[j].z,s.period.z)};
  long double dv[3]={float(s.v[i].x-s.v[j].x),float(s.v[i].y-s.v[j].y),float(s.v[i].z-s.v[j].z)};
  long double a=sqrtl(d[0]*d[0]+d[1]*d[1]+d[2]*d[2]);
  long double l0=float(s.rest[edge]),R=s.r0[k],T=s.t[k],q=s.q[k],rr=1/R,ss=(1-rr)*(1-rr);
  long double K=powl(l0,q)*T*(.25L/ss-.25L+rr);
  long double mu=(long double).433f*(T*(-.25L/ss+.25L+.5L*rr/(ss*(1-rr)))/l0+K*(q+1)/powl(l0,q+1));
  long double lambda=mu/s.mu[k];K/=lambda;long double extension=std::min(a/(l0*R),(long double).99f);
  // Literal branch uses double .99 and assigns float .99f.
  if(a/(l0*R)<.99L)extension=a/(l0*R);
  long double denom=std::max(powl(a,q+1),.01L),w[3][3],trace=0;
  int ki,kj;std::memcpy(&ki,&s.v[i].w,4);std::memcpy(&kj,&s.v[j].w,4);
  for(int row=0;row<3;++row)for(int col=0;col<3;++col)w[row][col]=normal_math(ki>kj,ki+row,kj+col);
  for(int row=0;row<3;++row)trace+=w[row][row]/3;
  long double longitudinal=(d[0]*dv[0]+d[1]*dv[1]+d[2]*dv[2])/a;
  long double radial=-T*(.25L/((1-extension)*(1-extension))-.25L+extension)/lambda/a+K/denom+(s.sc[k]*trace-s.gc[k]*longitudinal)/a;
  Vec result;
  for(int row=0;row<3;++row){long double tensor=0;for(int col=0;col<3;++col)tensor+=(.5L*(w[row][col]+w[col][row])-(row==col?trace:0))*d[col];
    result.a[row]=d[row]*radial-s.gt[k]*dv[row]+s.st[k]*tensor/a;}
  return result;
}
static uint64_t full_math(const State&s,bool strict){
  uint64_t failures=0;long double largest=0,worst_actual=0,worst_ideal=0,worst_sumabs=0;int worst=-1,worst_axis=-1;
  for(int i=0;i<s.n;++i){Vec expected,sumabs;for(int p=0;p<s.nb[i];++p){Vec v=pair_math(s,i,i+p*s.padding);for(int k=0;k<3;++k){expected.a[k]+=v.a[k];sumabs.a[k]+=fabsl(v.a[k]);}}
    double actual[3]={s.x[i],s.y[i],s.z[i]};for(int k=0;k<3;++k){++checks;
      long double e=fabsl(actual[k]-expected.a[k])/std::max(1.L,fabsl(expected.a[k]));
      if(!std::isfinite(actual[k])||!std::isfinite(expected.a[k])||e>1e-3L){
        if(!strict&&failures<5)std::printf("math discrepancy atom=%d axis=%d actual=%.17g ideal=%.18Lg sum_abs_pairs=%.18Lg\n",i,k,actual[k],expected.a[k],sumabs.a[k]);
        ++failures;
      }
      if(e>largest){largest=e;worst=i;worst_axis=k;worst_actual=actual[k];worst_ideal=expected.a[k];worst_sumabs=sumabs.a[k];}}
  }
  std::printf("independent long-double force fields=%d failures_at_runbook_1e-3=%llu max_scaled_error=%.9Lg worst_atom=%d%s\n",s.n*3,(unsigned long long)failures,largest,worst,strict?"":" (source-precision diagnostic)");
  if(!strict&&failures)std::printf("worst axis=%d actual=%.18Lg ideal=%.18Lg sum_abs_pairs=%.18Lg; original FP32 pipeline unchanged, tolerance NOT widened\n",worst_axis,worst_actual,worst_ideal,worst_sumabs);
  if(strict)require(failures==0,"independent force mathematics");
  return failures;
}

static long double conservative(long double a,long double l0,long double R,long double T,long double q,long double target){
  long double rr=1/R,sq=(1-rr)*(1-rr),K=powl(l0,q)*T*(.25L/sq-.25L+rr);
  long double mu=(long double).433f*(T*(-.25L/sq+.25L+.5L*rr/(sq*(1-rr)))/l0+K*(q+1)/powl(l0,q+1));
  long double lambda=mu/target;K/=lambda;long double s=std::min(a/(l0*R),(long double).99f);
  return -T*(.25L/((1-s)*(1-s))-.25L+s)/lambda+K*a/std::max(powl(a,q+1),.01L);
}
static long double potential(long double a,long double l0,long double R,long double T,long double q,long double target){
  long double rr=1/R,sq=(1-rr)*(1-rr),K=powl(l0,q)*T*(.25L/sq-.25L+rr);
  long double lambda=(long double).433f*(T*(-.25L/sq+.25L+.5L*rr/(sq*(1-rr)))/l0+K*(q+1)/powl(l0,q+1))/target;K/=lambda;
  long double cap=(long double).99f,s=std::min(a/(l0*R),cap);
  long double H=.25L/(1-s)-.25L*s+.5L*s*s;
  long double U=T*l0*R/lambda*H;
  if(a>cap*l0*R)U+=T/lambda*(.25L/((1-cap)*(1-cap))-.25L+cap)*(a-cap*l0*R);
  long double cut=powl(.01L,1/(q+1));
  if(a>=cut)U+=q==1?-K*logl(a):K/(q-1)*powl(a,1-q);
  else{long double at=q==1?-K*logl(cut):K/(q-1)*powl(cut,1-q);U+=at-.5L*K/.01L*(a*a-cut*cut);}
  return U;
}
static void mathematics(){
  // TEA zero/one/four/sixteen round fixtures, unsigned overflow, signed extremes.
  for(int rounds: {0,1,4,16})for(uint32_t a: {0U,1U,0xffffffffU,0x80000000U,0x3f800000U})
    for(uint32_t b: {0U,1U,0xffffffffU,0x80000000U,0x3f000000U}){
      uint32_t u=a,v=b,x=a,y=b;tea_core(rounds,u,v);modular_tea(rounds,x,y);require(u==x&&v==y,"independent TEA residues");}
  // Published constants anchored by explicit one-round all-zero arithmetic.
  uint32_t a=0,b=0;tea_core(1,a,b);require(a==0xf5777671U&&b==0x10e81f76U,"TEA zero fixture");
  for(int i=0;i<20000;++i){int u=0x3e000000+i*23,v=0x3f800000-i*17;
    near(gaussian_TEA_fast(4,u>v,u,v),normal_math(u>v,u,v),"independent bounded sine/log Gaussian");}
  require(minimum_image(.25f,.5f)==-.25f&&minimum_image(-.25f,.5f)==.25f,"periodic half ties");
  require(minimum_image(.8f,.5f)==float(.8f-.5f),"source single-wrap, not nearest-image");
  require(bound(std::numeric_limits<float>::quiet_NaN(),-4,4)==4,"source minnum NaN clamp");
  for(long double q: {.6L,1.L,1.4L})for(long double radius: {.01L,.13L,.2L,.5L,.9L}){
    long double h=1e-8L,grad=-(potential(radius+h,.3L,1.7L,.4L,q,.7L)-potential(radius-h,.3L,1.7L,.4L,q,.7L))/(2*h);
    near(conservative(radius,.3L,1.7L,.4L,q,.7L),grad,"independent piecewise potential derivative");}
  for(int j=1;j<=1000;++j){long double d[3]={j*.001L,.2L,-.3L},v[3]={-.3L,j*.002L,.1L};
    long double rr=0,dot=0,vv=0;for(int k=0;k<3;++k){rr+=d[k]*d[k];dot+=d[k]*v[k];vv+=v[k]*v[k];}
    long double power=0;for(int k=0;k<3;++k)power+=v[k]*(-.4L*d[k]*dot/rr-.2L*v[k]);
    near(power,-.4L*dot*dot/rr-.2L*vv,"viscous dissipation identity");require(power<=0,"nonpositive drag power");}
  std::printf("independent TEA/Gaussian/piecewise WLC-power potential/drag/boundaries PASS\n");
}
static void fixtures(){
  mathematics();
  for(int n: {0,1,2,31,32,33,63,64,65,127,128,129,255,256,257,513}){
    State original(n);original.fixture();
    for(int lanes: {1,7,32,128})for(int teams: {1,3,8}){
      State a=original,b=original;for(int rep=0;rep<3;++rep){a.call(false,teams,lanes);b.call(true,teams,lanes);exact_forces(a,b);}
      State first=original;first.call(false,teams,lanes);full_math(first,true);
    }
  }
  // Every type, maximum source row length, nonunit padding, underfilled tables,
  // oversized and undersized grids. These are test fixtures, not standard sizes.
  State strided(257);strided.fixture();strided.padding=7;
  for(int i=0;i<strided.n;++i)strided.nb[i]=32;
  for(int lanes: {1,7,32,128})for(int teams: {1,3,8}){
    State a=strided,b=strided;a.call(false,teams,lanes);b.call(true,teams,lanes);exact_forces(a,b);
    std::vector<int> visits(strided.n);
    for(int team=0;team<teams;++team)for(int lane=0;lane<lanes;++lane)
      for(int i=team*lanes+lane;i<strided.n;i+=teams*lanes)++visits[i];
    for(int count:visits)require(count==1,"logical lane coverage exactly once");
    full_math(a,true);
  }
  State pair(2);pair.fixture();pair.c[0]={.05f,.1f,.12f,0};pair.c[1]={.13f,.17f,.15f,0};
  pair.nb[0]=pair.nb[1]=1;pair.bonds[0]={1,3};pair.bonds[1]={0,3};pair.rest[0]=pair.rest[1]=.2;
  pair.call(false,1,128);near(pair.x[0],-pair.x[1],"reciprocal pair X");near(pair.y[0],-pair.y[1],"reciprocal pair Y");near(pair.z[0],-pair.z[1],"reciprocal pair Z");
  State empty(1);empty.fixture();empty.nb[0]=0;empty.call(false,1,128);require(empty.x[0]==0&&empty.y[0]==0&&empty.z[0]==0,"empty bond row");
  State singular(1);singular.fixture();singular.nb[0]=1;singular.bonds[0]={1,0};singular.c[1]=singular.c[0];singular.call(false,1,128);
  require(!std::isfinite(singular.x[0]),"source coincident-atom singularity exposed, not hidden");
  bool caught=false;try{empty.call(false,0,128);}catch(const std::invalid_argument&){caught=true;}require(caught,"invalid logical geometry rejected");
}

static void read_bytes(std::ifstream&in,void*p,size_t n){in.read(static_cast<char*>(p),n);require(bool(in),"state read length");}
static void compare_bytes(std::ifstream&in,const void*p,size_t n){std::vector<char>b(n);read_bytes(in,b.data(),n);require(!std::memcmp(b.data(),p,n),"actual serialized input/state byte comparison");checks+=n;}
static void verify_dump(const char*prefix,int repeat){
  State s(1000000);Draws rng;s.generate(rng);rng.state();
  for(unsigned phase=0;phase<2;++phase){
    std::ifstream in(std::string(prefix)+"."+std::to_string(phase)+".state",std::ios::binary);require(bool(in),"actual native state exists");
    uint64_t h[8]={phase,uint64_t(repeat),19937,1000000,1,32,7813,128};compare_bytes(in,h,sizeof(h));
    float p[3]={.5f,.5f,.5f};compare_bytes(in,p,sizeof(p));size_t nodes=s.n+1,edges=2*s.n+1;
    compare_bytes(in,s.c.data(),nodes*16);compare_bytes(in,s.v.data(),nodes*16);compare_bytes(in,s.nb.data(),nodes*4);
    compare_bytes(in,s.bonds.data(),edges*8);compare_bytes(in,s.rest.data(),edges*8);
    for(const float*a: {s.r0.data(),s.t.data(),s.mu.data(),s.q.data(),s.gc.data(),s.gt.data(),s.sc.data(),s.st.data()})compare_bytes(in,a,nodes*4);
    if(phase){
      // Force increments now carry FP64 intermediates. Verify physical source
      // calls in their actual order; the former FP32 dyadic shortcut is invalid.
      require(repeat>=1&&repeat<=1000,"source accumulation verification repeat range");
      for(int rep=0;rep<repeat;++rep)s.call(true,7813,128);
    }
    compare_bytes(in,s.x.data(),nodes*8);compare_bytes(in,s.y.data(),nodes*8);compare_bytes(in,s.z.data(),nodes*8);
    char extra;require(!in.read(&extra,1),"no extra state bytes");
    std::ifstream ri(std::string(prefix)+"."+std::to_string(phase)+".rng");std::ostringstream actual;actual<<ri.rdbuf();
    std::ostringstream expected;expected<<rng.g<<'\n'<<rng.d<<'\n'<<rng.f<<'\n'<<rng.i<<'\n';require(actual.str()==expected.str(),"all actual RNG state/distributions, no extra draws");
  }
  std::printf("actual native state all inputs/ghosts/three full source force arrays/repetition accumulation/RNG PASS\n");
}
int main(int argc,char**argv)try{
  if(argc==1||std::string(argv[1])=="--fixtures")fixtures();
  else if(std::string(argv[1])=="--full"){
    mathematics();State s(1000000);Draws rng;s.generate(rng);rng.state();State control=s;
    s.call(false,7813,128);control.call(true,7813,128);exact_forces(s,control);
    // Native source has random nonphysical coefficients and no error tolerance;
    // quantify precision separately without changing source math or thresholds.
    uint64_t drift=full_math(s,false);std::printf("full-source exact comparison=3000003 fields PASS; ideal-math drift fields=%llu\n",(unsigned long long)drift);
    if(drift){std::printf("checks=%llu SOURCE_EQUIVALENT_WITH_MATH_LIMIT (exit 2, not ideal-math PASS)\n",(unsigned long long)checks);return 2;}
  }else if(argc==4&&std::string(argv[1])=="--state")verify_dump(argv[2],std::stoi(argv[3]));
  else throw std::invalid_argument("accuracy [--fixtures|--full|--state prefix repeat]");
  std::printf("checks=%llu PASS\n",(unsigned long long)checks);return 0;
}catch(const std::exception&e){std::fprintf(stderr,"accuracy FAIL: %s checks=%llu\n",e.what(),(unsigned long long)checks);return 1;}
