// Independent mathematics and captured-state validation, outside native timing.
#include "aidw.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

static unsigned long long checks = 0, math_pairs = 0;
static double max_error = 0;
static void require(bool ok, const char *what) {
  ++checks;
  if (!ok) throw std::runtime_error(what);
}
static bool bits(float x,float y) { return std::memcmp(&x,&y,4)==0; }

// Independent glibc additive RNG recurrence (not a second srand/rand run).
// Park-Miller seed expansion, degree 31, separation 3, 310 discarded draws.
struct Random {
  uint32_t state[31];
  int front=3, rear=0;
  explicit Random(int seed) {
    int64_t x=seed; state[0]=seed;
    for(int i=1;i<31;++i) { x=16807*x%2147483647; state[i]=uint32_t(x); }
    for(int i=0;i<310;++i) next();
  }
  uint32_t next() {
    uint32_t x=state[front]+state[rear]; state[front]=x;
    if(++front==31) front=0;
    if(++rear==31) rear=0;
    return (x>>1)&0x7fffffff;
  }
};

// Mathematically separate fuzzy piecewise-linear map. Preserve the source's
// deliberate a1 (not a2) start above 0.3, including its discontinuity.
static double power_from_u(double u) {
  if(u<=double(0.1f)) return 1.5;
  if(u<=double(0.3f)) return 1.5+2.5*(u-double(0.1f));
  if(u<=double(0.5f)) return 1.5+5.0*(u-double(0.3f));
  if(u<=double(0.7f)) return 2.5+2.5*(u-double(0.5f));
  if(u<=double(0.9f)) return 3.0+2.5*(u-double(0.7f));
  return 3.5;
}
static double exponent(float observed,int n,float area) {
  double statistic=2*double(observed)*std::sqrt(double(n)/area);
  double u=statistic<0 ? 0 : statistic>=2 ? 1 :
    (1-std::cos(std::acos(-1.0)*statistic/2))/2;
  return power_from_u(u);
}
static double mathematical(const float *x,const float *y,const float *z,int n,
                           float qx,float qy,float observed,float area) {
  double p=exponent(observed,n,area);
  // Geometric distance (not the production squared-FP32-distance expression),
  // double inverse-power weights and long-double sums are diagnostic only.
  long double norm=0, weighted=0;
  for(int j=n-1;j>=0;--j) {
    double r=std::hypot(double(qx)-x[j],double(qy)-y[j]);
    ++math_pairs;
    if(r==0) return z[j]; // mathematical limit; source intentionally yields NaN
    double w=std::exp(-p*std::log(r));
    norm+=w; weighted+=static_cast<long double>(w)*z[j];
  }
  return double(weighted/norm);
}
static void comparison(float actual,double expected) {
  require(std::isfinite(actual)&&std::isfinite(expected),"nonfinite comparison");
  double error=std::fabs(double(actual)-expected);
  max_error=std::max(max_error,error);
  require(error<=EPS,"independent inverse-power interpolation exceeds source EPS=1");
}
static void trace_equal(const Trace &a,const Trace &b) {
  require(bits(a.observed,b.observed),"observed statistic mismatch");
  require(bits(a.expected,b.expected),"expected statistic mismatch");
  require(bits(a.statistic,b.statistic),"normalized statistic mismatch");
  require(bits(a.membership,b.membership),"membership mismatch");
  require(bits(a.half_power,b.half_power),"adaptive power mismatch");
  require(bits(a.sum,b.sum),"FP32 denominator/order mismatch");
  require(bits(a.weighted,b.weighted),"FP32 numerator/order mismatch");
}

static void fixture(int n,int m,int mode) {
  std::vector<float> x(n),y(n),z(n),qx(m),qy(m),obs(m),ref(m),naive(m),tiled(m);
  std::vector<Trace> rt(m),nt(m),tt(m);
  float area=float(n)*4; // expected distance exactly 1
  for(int i=0;i<n;++i) {
    x[i]=float(i%17)*0.7f-5.f; y[i]=float(i/17)*0.3f-2.f;
    z[i]=mode==1 ? 37.25f : float((i*31)%127)-60.f;
  }
  for(int i=0;i<m;++i) {
    qx[i]=float(i%23)*0.23f+0.011f; qy[i]=float(i%19)*0.37f+0.017f;
    obs[i]=float(i%31)*0.09f-0.2f;
  }
  source_reference(x.data(),y.data(),z.data(),n,qx.data(),qy.data(),ref.data(),m,area,obs.data(),rt.data());
  AIDW_Kernel(x.data(),y.data(),z.data(),n,qx.data(),qy.data(),naive.data(),m,area,obs.data(),nt.data());
  AIDW_Kernel_Tiled(x.data(),y.data(),z.data(),n,qx.data(),qy.data(),tiled.data(),m,area,obs.data(),tt.data());
  float lo=*std::min_element(z.begin(),z.end()), hi=*std::max_element(z.begin(),z.end());
  for(int i=0;i<m;++i) {
    require(bits(ref[i],naive[i])&&bits(ref[i],tiled[i]),"fixture source output mismatch");
    trace_equal(rt[i],nt[i]); trace_equal(rt[i],tt[i]);
    comparison(naive[i],mathematical(x.data(),y.data(),z.data(),n,qx[i],qy[i],obs[i],area));
    require(naive[i]>=lo-0.001 && naive[i]<=hi+0.001,"convex positive weights violated");
    if(mode==1) require(std::fabs(naive[i]-37.25f)<0.001,"constant plane not reproduced");
  }
}

static void known() {
  // Equal-distance square: center average is independent of adaptive exponent.
  float x[]={-1,1,1,-1}, y[]={-1,-1,1,1}, z[]={2,4,8,10};
  float qx[12]={},qy[12]={},obs[12],out[12],tile[12]; Trace t[12];
  const double u[]={0,.05,.1,.10001,.25,.29999,.30001,.4,.5,.6,.8,.99};
  for(int i=0;i<12;++i) obs[i]=float(2*std::acos(1-2*u[i])/std::acos(-1.0));
  AIDW_Kernel(x,y,z,4,qx,qy,out,12,16,obs,t);
  AIDW_Kernel_Tiled(x,y,z,4,qx,qy,tile,12,16,obs);
  for(int i=0;i<12;++i) {
    require(std::fabs(out[i]-6.f)<0.00001,"square center must equal mean");
    require(bits(out[i],tile[i]),"square tiled mismatch");
    require(std::fabs(t[i].half_power*2-exponent(obs[i],4,16))<0.00001,"known adaptive exponent mismatch");
  }
  require(power_from_u(.3)<2.001 && power_from_u(.30001)<1.501,"source fuzzy discontinuity lost");
  // Distances 1 and 2, power 1.5; independent closed form.
  float ax[]={0,3},ay[]={0,0},az[]={10,20},px=1,py=0,o=0,r=0,s=0;
  AIDW_Kernel(ax,ay,az,2,&px,&py,&r,1,8,&o);
  AIDW_Kernel_Tiled(ax,ay,az,2,&px,&py,&s,1,8,&o);
  double w=1/std::sqrt(8.0), expected=(10+20*w)/(1+w);
  require(std::fabs(r-expected)<0.00001 && bits(r,s),"inverse power closed form mismatch");
  // Singular source semantics are not silently replaced by the limiting value.
  px=0;
  AIDW_Kernel(ax,ay,az,2,&px,&py,&r,1,8,&o);
  AIDW_Kernel_Tiled(ax,ay,az,2,&px,&py,&s,1,8,&o);
  require(std::isnan(r)&&std::isnan(s),"zero-distance source NaN semantics changed");
  float gold=10;
  require(!verify(&gold,&r,1,EPS),"native validator incorrectly accepts NaN");
  require(mathematical(ax,ay,az,2,px,py,o,8)==10,"coincidence mathematical limit mismatch");
  printf("Zero-distance diagnostic: source NaN; mathematical limit 10; finite gate rejects\n");
}

static void read_items(FILE *f,void *p,size_t size,size_t n) {
  if(fread(p,size,n,f)!=n) throw std::runtime_error("short dump");
}
static void captured(const char *path) {
  FILE *f=fopen(path,"rb");
  if(!f) throw std::runtime_error("cannot open captured state");
  int h[5];float area;
  read_items(f,h,4,5);read_items(f,&area,4,1);
  require(h[0]==0x41494457&&h[1]>0&&h[2]==h[1]&&h[3]>0&&h[4]!=0,"invalid dump header/check disabled");
  int n=h[1],m=h[2];
  std::vector<float> a[11];std::vector<Trace> t[3];
  for(int k=0;k<11;++k) {a[k].resize(k<3||k==5 ? n:m);read_items(f,a[k].data(),4,a[k].size());}
  for(int k=0;k<3;++k) {t[k].resize(m);read_items(f,t[k].data(),sizeof(Trace),m);}
  require(fgetc(f)==EOF,"trailing dump data");fclose(f);
  require(area==4000000.f,"source area changed");
  Random rng(123);
  require(RAND_MAX==2147483647,"RNG audit requires documented glibc RAND_MAX");
  for(int i=0;i<n;++i) for(int k=0;k<3;++k)
    require(bits(a[k][i],float(rng.next())/float(2147483647)*1000),"source data RNG/order mismatch");
  for(int i=0;i<m;++i) for(int k=3;k<5;++k)
    require(bits(a[k][i],float(rng.next())/float(2147483647)*1000),"source query RNG/order mismatch");
  for(int i=0;i<n;++i)
    require(bits(a[5][i],float(rng.next())/float(2147483647)*3),"source avg_dist RNG/order mismatch");
  printf("Captured RNG/input audit PASS: n=%d m=%d draws=%lld iterations=%d\n",n,m,6LL*n,h[3]);fflush(stdout);
  double zlo=*std::min_element(a[2].begin(),a[2].end()),zhi=*std::max_element(a[2].begin(),a[2].end());
  // All actual outputs, not selected fixtures or a second production call.
  for(int i=0;i<m;++i) {
    for(int k=6;k<11;++k) {
      require(std::isfinite(a[k][i]),"nonfinite full captured output");
      require(bits(a[6][i],a[k][i]),"actual source CPU output/order mismatch");
    }
    trace_equal(t[0][i],t[1][i]);trace_equal(t[0][i],t[2][i]);
    require(bits(t[0][i].observed,a[5][i]),"actual observed statistic differs from input");
    require(std::fabs(t[0][i].half_power*2-exponent(a[5][i],n,area))<0.00001,"actual adaptive power/math mismatch");
    require(a[10][i]>=zlo-0.001&&a[10][i]<=zhi+0.001,"actual convex output bounds violated");
  }
  printf("Captured all-array source FP32/finite/trace gate PASS: %d outputs x5, %d traces x3\n",m,m);fflush(stdout);
  for(int i=0;i<m;++i) {
    double expected=mathematical(a[0].data(),a[1].data(),a[2].data(),n,a[3][i],a[4][i],a[5][i],area);
    comparison(a[10][i],expected);
    if((i+1)%1024==0) {printf("Independent actual inverse-power coverage %d/%d max_abs=%.9g\n",i+1,m,max_error);fflush(stdout);}
  }
  printf("Captured full input/statistic/power/source/output/math gate PASS: n=%d iterations=%d\n",n,h[3]);
}
int main(int argc,char **argv) {
  try {
    if(argc==2) captured(argv[1]);
    else {
      require(argc==1,"usage: check [actual-state.bin]");
      const int shapes[][2]={{1,1},{2,3},{7,19},{255,257},{256,256},{257,259},{511,513},{512,17},{513,257}};
      for(const auto &shape:shapes) {fixture(shape[0],shape[1],0);fixture(shape[0],shape[1],1);}
      known();
    }
    printf("AIDW independent/source gates PASS checks=%llu math_pairs=%llu max_abs=%.9g EPS=%d\n",checks,math_pairs,max_error,EPS);
    return 0;
  } catch(const std::exception &e) {fprintf(stderr,"AIDW check FAIL: %s (checks=%llu)\n",e.what(),checks);return 1;}
}
