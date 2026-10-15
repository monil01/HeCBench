// Test-only independent Gauss-Legendre projection and source CPU controls.
#include "kernels.h"
#include "reference.h"
#include "tables.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>

static uint64_t checks=0;
static long double max_scaled=0, max_abs=0, max_coefficient=0;
static void require(bool ok,const char* message) {
  ++checks; if (!ok) throw std::runtime_error(message);
}
static void math_close(double actual,long double expected) {
  long double error=fabsl(actual-expected), scale=std::max(1.L,fabsl(expected));
  max_abs=std::max(max_abs,error); max_scaled=std::max(max_scaled,error/scale);
  require(std::isfinite(actual) && std::isfinite(expected) && error<=1e-3L*scale,
          "independent mathematical mismatch at fixed runbook tolerance");
}
static void exact(double a,double b) {
  require(std::isfinite(a) && std::memcmp(&a,&b,sizeof(double))==0,"source/RNG FP64 bit mismatch");
}

// A separate, literal MT19937 state recurrence and canonical two-draw bitmath.
// Production keeps its original standard engine and distributions unchanged.
struct Bits {
  uint32_t state[624]; int index=624;
  explicit Bits(uint32_t seed) {
    state[0]=seed;
    for (uint32_t i=1;i<624;++i) state[i]=1812433253u*(state[i-1]^(state[i-1]>>30))+i;
  }
  uint32_t next() {
    if (index==624) {
      for (int i=0;i<624;++i) {
        uint32_t y=(state[i]&0x80000000u)|(state[(i+1)%624]&0x7fffffffu);
        state[i]=state[(i+397)%624]^(y>>1)^((y&1u)?0x9908b0dfu:0u);
      }
      index=0;
    }
    uint32_t y=state[index++]; y^=y>>11; y^=(y<<7)&0x9d2c5680u;
    y^=(y<<15)&0xefc60000u; return y^(y>>18);
  }
  double unit() {
    double low=next(),high=next();
    double value=(low+high*4294967296.0)/18446744073709551616.0;
    return value<1.0 ? value : std::nextafter(1.0,0.0);
  }
};
static void input(int seed,double* c) {
  Bits bits{uint32_t(seed)};
  for (int n=1;n<64;++n) c[n]=bits.unit()*(6.0-(-6.0))+(-6.0);
  c[0]=bits.unit()*(0.9-0.1)+0.1; c[64]=0;
}
static long double binomial_alpha(int n) {
  if(n<0) return 0;
  long double value=1;
  for(int j=1;j<=n;++j) value*=((long double)n+j)/(2.L*j);
  return value;
}

// 192-point rule integrates degree<=383. P_(2l) f^2 has degree<=378.
// Test-only basis values are quadrature geometry, never production caches.
struct Quadrature {
  long double x[192],w[192],p[192][64];
  Quadrature() {
    const long double pi=acosl(-1.L);
    for(int i=0;i<96;++i) {
      long double z=cosl(pi*(i+.75L)/192.5L),derivative=0;
      for(int iteration=0;iteration<100;++iteration) {
        long double a=1,b=z;
        for(int n=2;n<=192;++n) { long double c=((2*n-1)*z*b-(n-1)*a)/n; a=b;b=c; }
        derivative=192*(z*b-a)/(z*z-1);
        long double next=z-b/derivative;
        if(fabsl(next-z)<=4*std::numeric_limits<long double>::epsilon()) { z=next;break; }
        z=next;
        require(iteration<99,"quadrature root failed to converge");
      }
      long double a=1,b=z;
      for(int n=2;n<=192;++n) { long double c=((2*n-1)*z*b-(n-1)*a)/n;a=b;b=c; }
      derivative=192*(z*b-a)/(z*z-1);
      x[i]=-z;x[191-i]=z; w[i]=w[191-i]=2/((1-z*z)*derivative*derivative);
    }
    for(int q=0;q<192;++q) {
      long double a=1,b=x[q]; p[q][0]=1;
      for(int n=2;n<=126;++n) {
        long double c=((2*n-1)*x[q]*b-(n-1)*a)/n;a=b;b=c;
        if(n%2==0) p[q][n/2]=b;
      }
    }
  }
  void rhs(double t,const double* c,long double* out) const {
    long double projection[64]={}, energy=0;
    for(int q=0;q<192;++q) {
      long double f=0;
      for(int n=63;n>=1;--n) f+=(long double)c[n]*p[q][n];
      long double square=f*f*w[q]/2;
      energy+=square;
      for(int l=1;l<64;++l) projection[l]+=square*p[q][l]*(4*l+1);
    }
    const long double pi=acosl(-1.L),k=pi*pi/3-2*1.2020569031595942L;
    const long double rate=5/(2*pi*pi*pi*pi);
    out[0]=-(long double)c[0]*(1+(long double)c[1]/10)/(3*(long double)t);
    for(int l=1;l<64;++l) {
      long double b=2.L*(14.L*l*l+7*l-2)/((4*l-1.L)*(4*l+3.L))-4.L/3;
      long double u=-(2*l-1.L)*(2*l+1.L)*(2*l+2.L)/((4*l+3.L)*(4*l+5.L));
      long double lower=(2*l-1.L)*(2*l)*(2*l+2.L)/((4*l-3.L)*(4*l-1.L));
      long double streaming=(u*c[l+1]+b-2.L*c[1]/15+lower*(l==1?1.L:c[l-1]))/t;
      long double cubic=energy*(2*l-1.L)*(l+1.L)*c[l]/3;
      out[l]=-streaming-(long double)c[0]*rate*((k+pi*pi*l*(2*l+1.L)/3)*c[l]+k*(projection[l]+cubic));
    }
  }
};
static void fields(const Quadrature& quad,double t,const double* c,const double* actual) {
  double source[65]; source[64]=123456;
  source_cpu::RHS_f(double_fact_table,fact_table,t,c,source);
  long double independent[64];quad.rhs(t,c,independent);
  for(int l=0;l<64;++l) { exact(actual[l],source[l]);math_close(actual[l],independent[l]); }
  require(source[64]==123456,"source wrote unused lane64");
}
static void fixtures(const Quadrature& quad) {
  Bits standard(5489u);
  for(uint32_t golden: {3499211612u,581869302u,3890346734u,3586334585u,545404204u})
    require(standard.next()==golden,"MT19937 known bit vector");
  for(int seed: {0,1,64,65,2062,2063}) {
    double independent[65],source[65]; input(seed,independent);
    std::mt19937 gen(seed);std::uniform_real_distribution<double> dis(-6.,6.),temp(.1,.9);
    for(int l=1;l<64;++l) source[l]=dis(gen);
    source[0]=temp(gen);source[64]=0;
    for(int l=0;l<=64;++l) exact(independent[l],source[l]);
  }
  long double fact=1,df[298];df[0]=df[1]=1;
  for(int i=2;i<298;++i) df[i]=i*df[i-2];
  for(int i=0;i<171;++i) {
    if(i) fact*=i;
    require(fabsl(fact_table[i]/fact-1)<1e-14L,"factorial coefficient table");
  }
  for(int i=0;i<298;++i) require(fabsl(double_fact_table[i]/df[i]-1)<1e-14L,"double factorial table");
  for(int i=-4;i<=189;++i) {
    double a=alpha(i,double_fact_table,fact_table);
    long double expected=binomial_alpha(i);
    long double error=fabsl(a-expected)/std::max(1.L,fabsl(expected));
    max_coefficient=std::max(max_coefficient,error);
    require(std::isfinite(a)&&error<1e-12L,"central binomial alpha math");
    exact(a,source_cpu::alpha(i,double_fact_table,fact_table));
    if(i>0&&i<=149) exact(a,double_fact_table[2*i-1]/fact_table[i]);
  }
  for(int degree=0;degree<384;++degree) {
    long double integral=0;
    for(int q=0;q<192;++q) integral+=quad.w[q]*powl(quad.x[q],degree);
    require(fabsl(integral-(degree%2?0.L:2.L/(degree+1)))<1e-15L,"Gauss exact monomial moment");
  }
  // All coefficient triples, including triangle zeros and m/n symmetry.
  for(int l=1;l<64;++l) for(int m=1;m<64;++m) for(int n=1;n<64;++n) {
    long double integral=0;
    for(int q=0;q<192;++q) integral+=quad.w[q]*quad.p[q][l]*quad.p[q][m]*quad.p[q][n];
    long double expected=integral*(4*l+1)/2;
    double actual=Omega(l,m,n,double_fact_table,fact_table);
    long double error=fabsl(actual-expected);
    max_coefficient=std::max(max_coefficient,error);
    require(std::isfinite(actual)&&error<1e-11L,"independent Gaunt coefficient quadrature");
    require(std::fabs(actual-Omega(l,n,m,double_fact_table,fact_table))<1e-12,"m/n coefficient symmetry");
  }
  for(int kind=0;kind<7;++kind) {
    double c[65]={},rhs[65]; c[0]=.5;
    if(kind==1) c[1]=1;
    if(kind==2) c[63]=-2;
    if(kind==3) { c[1]=-2;c[3]=.125;c[17]=3; }
    if(kind==4) { input(64,c);c[0]=0; }
    if(kind==5) input(2062,c);
    if(kind==6) for(int n=1;n<64;++n) c[n]=(n%2?-1.:1.)/n;
    for(double t: {.2,1.,199.9999999999929}) {
      rhs[64]=123456;
      RHS_f(double_fact_table,fact_table,t,c,rhs);
      require(rhs[64]==123456,"production wrote inactive lane64");
      fields(quad,t,c,rhs);
      if(kind==0) {
        math_close(rhs[0],-.5L/(3*t));math_close(rhs[1],-22.L/(7*t));math_close(rhs[2],-100.L/(231*t));
      }
    }
  }
  double previous=.1;int count=0;
  for(double t=.1+.1;t<=200;t+=.1) { require(t>previous,"source time monotonicity");previous=t;++count; }
  require(count==1999,"actual floating source-loop physical call count");
}
static void read(FILE* f,void* p,size_t n) { require(std::fread(p,1,n,f)==n,"truncated actual record"); }
static void csv_row(FILE* f,double t,const double* values) {
  if(!f) return;
  char actual[512],expected[512];
  std::snprintf(expected,sizeof(expected),"%.5e %.5e %.5e %.5e %.5e \n",t,values[0],values[1],values[2],values[3]);
  require(std::fgets(actual,sizeof(actual),f)!=nullptr && std::strcmp(actual,expected)==0,
          "original DUMP row byte mismatch");
}
static void actual(const Quadrature& quad,const char* path,const char* csv) {
  FILE* f=std::fopen(path,"rb");require(f!=nullptr,"cannot open capture");
  uint32_t h[4];read(f,h,sizeof(h));
  require(h[0]==0x4c434931u&&h[1]==64&&h[2]==1999&&h[3]==1,"capture header");
  FILE* dump=csv?std::fopen(csv,"r"):nullptr;
  require(!csv || dump,"cannot open DUMP output");
  double first[65];input(64,first);csv_row(dump,.1,first);
  int seed=64,count=0;
  for(double time=.1+.1;time<=200;time+=.1) {
    uint32_t saved_seed;double t,c[65],n[64],generated[65];
    read(f,&saved_seed,4);read(f,&t,8);read(f,c,sizeof(c));read(f,n,sizeof(n));
    require(saved_seed==uint32_t(seed),"actual seed sequence");exact(t,time);input(seed,generated);
    for(int l=0;l<65;++l) exact(c[l],generated[l]);
    csv_row(dump,t,n);
    fields(quad,t,c,n);++seed;++count;
  }
  uint32_t saved;double final[65],expected[65];read(f,&saved,4);read(f,final,sizeof(final));
  require(saved==uint32_t(seed)&&count==1999,"final seed/call count");input(seed,expected);
  for(int l=0;l<65;++l) exact(final[l],expected[l]);
  require(std::fgetc(f)==EOF,"extra capture bytes");require(std::fclose(f)==0,"capture close failed");
  if(dump) { require(std::fgetc(dump)==EOF,"extra CSV rows");require(std::fclose(dump)==0,"CSV close failed"); }
  std::printf("EVERY actual record: calls=%d RHS=%d inputs=%d final_seed=%d\n",count,count*64,count*65+65,seed);
}
int main(int argc,char** argv) try {
  Quadrature quad;
  if(argc==1) fixtures(quad);
  else if(argc==2 || argc==3) actual(quad,argv[1],argc==3?argv[2]:nullptr);
  else throw std::runtime_error("usage: accuracy [actual.bin [original_output.csv]]");
  std::printf("PASS checks=%llu max_abs=%.12Lg max_scaled=%.12Lg coefficient_max=%.12Lg\n",
              (unsigned long long)checks,max_abs,max_scaled,max_coefficient);
  return 0;
} catch(const std::exception& e) {std::fprintf(stderr,"accuracy FAIL: %s\n",e.what());return 2;}
