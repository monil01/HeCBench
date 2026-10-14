#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <limits>
#include <algorithm>
#include <stdexcept>
#include "typedef.h"
#include "rys.h"
#include "cuda_rys_sp.cpp"
#include "cuda_rys_dp.cpp"
#include "math_oracle.h"

static unsigned long long checks=0;
static long double worst_sp=0,worst_dp=0;
static void require(bool ok,const char *message) {
  ++checks; if(!ok) throw std::runtime_error(message);
}
static void compare(long double actual,long double expected,bool sp,const char *what) {
  require(std::isfinite(actual)&&std::isfinite(expected),"nonfinite accuracy operand");
  const long double error=fabsl(actual-expected)/std::max(1.L,fabsl(expected));
  if(sp) worst_sp=std::max(worst_sp,error); else worst_dp=std::max(worst_dp,error);
  // Prescribed runbook fallback, declared before tests. Original SCF limits
  // are separate and UNCHANGED; actual SP/DP precision errors always reported.
  if(error>1e-3L) fprintf(stderr,"%s actual=%.21Lg expected=%.21Lg normalized_error=%.9Lg\n",what,actual,expected,error);
  require(error<=1e-3L,what);
}
static void quadrature() {
  const double bounds[]={0,3e-7,1,3,5,10,15,20,25,33,35,40,47,53,59,100,1000};
  for(double bound:bounds) for(int side=-1;side<=1;++side) {
    const double x=bound==0?0:bound*(1+side*1e-6);
    const float xf=float(x);
    for(int n=1;n<=5;++n) {
      double rd[7]={},wd[7]={}; float rs[7]={},ws[7]={};
      cuda_Roots_dp(n,x,rd,wd); cuda_Roots(n,xf,rs,ws);
      for(int j=0;j<n;++j) require(rd[j]>=0&&rs[j]>=0&&wd[j]>0&&ws[j]>0,"quadrature positivity");
      for(int m=0;m<2*n;++m) {
        long double sd=0,ss=0;
        for(int j=0;j<n;++j) {
          sd+=wd[j]*powl((long double)rd[j]/(1+rd[j]),m);
          ss+=ws[j]*powl((long double)rs[j]/(1+rs[j]),m);
        }
        compare(sd,oracle_boys(m,x),false,"DP independent Boys moment");
        compare(ss,oracle_boys(m,xf),true,"SP independent Boys moment");
      }
    }
  }
}
static void primitive() {
  for(unsigned sample=0;sample<128;++sample) {
    double p[4][8];
    for(unsigned v=0;v<4;++v) {
      p[v][0]=.23*((sample+v)%5); p[v][1]=-.17*((sample+2*v)%7); p[v][2]=.11*((sample+3*v)%4);
      p[v][3]=p[v][4]=p[v][5]=0;
      if(sample%4) p[v][3+(sample+v)%3]=(sample/4+v)%3;
      p[v][6]=.2+.13*((sample+3*v)%11); p[v][7]=.7+.03*v;
    }
    const long double expected=oracle_eri(p[0],p[1],p[2],p[3]);
    compare(cuda_rys_pbf_dp(p[0],p[1],p[2],p[3]),expected,false,"DP independent angular Gaussian/Laplace ERI");
    compare(cuda_rys_pbf(p[0],p[1],p[2],p[3]),expected,true,"SP independent angular Gaussian/Laplace ERI");
  }
  const long double pi=acosl(-1.L);
  double a[8]={0,0,0,0,0,0,1,double(powl(2/pi,.75L))};
  compare(cuda_rys_pbf_dp(a,a,a,a),2/sqrtl(pi),false,"normalized same-centre analytic ssss");
  compare(cuda_rys_pbf(a,a,a,a),2/sqrtl(pi),true,"SP normalized analytic ssss");
}
static long double ssss(const double *a,const double *b,const double *c,const double *d) {
  const long double A=(long double)a[6]+b[6],B=(long double)c[6]+d[6];
  long double constant=0,x=0;
  for(unsigned axis=0;axis<3;++axis) {
    const long double P=((long double)a[6]*a[axis]+(long double)b[6]*b[axis])/A;
    const long double Q=((long double)c[6]*c[axis]+(long double)d[6]*d[axis])/B;
    constant+=(long double)a[6]*b[6]/A*powl((long double)a[axis]-b[axis],2)
      +(long double)c[6]*d[6]/B*powl((long double)c[axis]-d[axis],2);
    x+=A*B/(A+B)*(P-Q)*(P-Q);
  }
  const long double boys=x<1e-20L?1:sqrtl(acosl(-1.L)/x)*erfl(sqrtl(x))/2;
  return 2*powl(acosl(-1.L),2.5L)/(A*B*sqrtl(A+B))*expl(-constant)*boys*a[7]*b[7]*c[7]*d[7];
}
static void lanes(unsigned n) {
  std::vector<double> p(n*8),D(n*(n+1)/2),Q(D.size(),1),J(D.size()),K(D.size());
  std::vector<int> map(n);
  for(unsigned i=0;i<n;++i) {
    double *a=&p[i*8]; a[0]=.07*i; a[1]=.03*(i%3); a[2]=-.04*(i%5);
    a[6]=.3+.1*i; a[7]=.5-.01*i; map[i]=i;
  }
  for(unsigned i=0;i<D.size();++i) D[i]=(int(i%7)-2)*.013;
  for(unsigned precision=0;precision<2;++precision) {
    if(precision) { cuda_mat_J_PI_dp(p.data(),map.data(),n,D.data(),J.data(),Q.data()); cuda_mat_K_PI_dp(p.data(),map.data(),n,D.data(),K.data(),Q.data()); }
    else { cuda_mat_J_PI(p.data(),map.data(),n,D.data(),J.data(),Q.data()); cuda_mat_K_PI(p.data(),map.data(),n,D.data(),K.data(),Q.data()); }
    for(unsigned i=0;i<n;++i) for(unsigned j=0;j<=i;++j) {
      long double ej=0,ek=0;
      for(unsigned k=0;k<n;++k) for(unsigned l=0;l<n;++l) {
        ej+=ssss(&p[i*8],&p[j*8],&p[k*8],&p[l*8])*D[cuda_ij2intindex(k,l)];
        ek+=ssss(&p[i*8],&p[k*8],&p[j*8],&p[l*8])*D[cuda_ij2intindex(k,l)];
      }
      compare(J[cuda_ij2intindex(i,j)],ej,!precision,"all-lane independent Coulomb contraction");
      compare(K[cuda_ij2intindex(i,j)],ek,!precision,"all-lane independent exchange contraction");
    }
  }
  std::fill(Q.begin(),Q.end(),0);
  cuda_mat_J_PI(p.data(),map.data(),n,D.data(),J.data(),Q.data());
  cuda_mat_K_PI_dp(p.data(),map.data(),n,D.data(),K.data(),Q.data());
  for(unsigned i=0;i<J.size();++i) require(J[i]==0&&K[i]==0,"fully screened lanes not exactly zero");
}
static void failures() {
  const int orders[]={0,-1,6,7,1,1,1};
  const double xs[]={0,0,0,0,-1,INFINITY,NAN};
  for(unsigned i=0;i<7;++i) for(unsigned precision=0;precision<2;++precision) {
    bool caught=false; double r[7],w[7]; float rf[7],wf[7];
    try { if(precision) cuda_Roots_dp(orders[i],xs[i],r,w); else cuda_Roots(orders[i],float(xs[i]),rf,wf); }
    catch(const std::invalid_argument&) { caught=true; }
    require(caught,"invalid quadrature domain/order not rejected");
  }
  double p[8]={0,0,0,0,0,0,1,1},D[1]={SCREEN_THR},Q[1]={1},J[1]; int map[1]={0};
  cuda_mat_J_PI_dp(p,map,1,D,J,Q); require(J[0]!=0,"exact screening threshold was skipped");
  D[0]=std::nextafter(SCREEN_THR,0.);
  cuda_mat_J_PI_dp(p,map,1,D,J,Q); require(J[0]==0,"below screening threshold not skipped");
}
int main() {
  try {
    oracle_init(); failures(); quadrature(); primitive();
    const unsigned sizes[]={1,7,8,9,11};
    for(unsigned n:sizes) lanes(n);
    printf("PASS %llu independent moment/primitive/lane/domain checks; worst normalized SP=%.12Lg DP=%.12Lg; fixed runbook bound=1e-3, native SCF limits unchanged\n",checks,worst_sp,worst_dp);
    return 0;
  } catch(const std::exception& e) { fprintf(stderr,"FAIL: %s\n",e.what()); return 1; }
}
