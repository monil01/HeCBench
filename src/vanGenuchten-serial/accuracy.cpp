// Test-only independent log-domain soil relations and derivative identities.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <climits>
#include <vector>
#include <stdexcept>
#include <exception>
#include <algorithm>
using std::abs;
#include "reference.h"
#include "kernel.h"
static unsigned long long checks=0,failures=0;
static long double maxima[3]={};
static void need(bool yes,const char*label){++checks;if(!yes){if(failures<12)std::fprintf(stderr,"FAIL %s\n",label);++failures;}}
static bool bits(double a,double b){return std::memcmp(&a,&b,8)==0;}
static long double softplus(long double x){return x>0?x+log1pl(expl(-x)):log1pl(expl(x));}
// Independent algebra, no calls to source pow/sqrt helpers or production.
static void ideal(long double ksat,long double pressure,long double*out){
  const long double aa=alpha,nn=n,delta=(long double)theta_S-theta_R;
  const long double mm=1-1/nn;
  if(pressure>=0){out[0]=0;out[1]=theta_S;out[2]=ksat;return;}
  long double head=-pressure*100,logu=nn*logl(aa*head),l=softplus(logu);
  long double logs=-mm*l,saturation=expl(logs);
  long double conductivity_factor=-expm1l(-mm*softplus(-logu));
  out[0]=100*delta*mm*nn/head*expl(logu-(mm+1)*l);
  out[1]=theta_R+delta*saturation;
  out[2]=ksat*expl(logs/2)*conductivity_factor*conductivity_factor;
}
static void math_check(double ksat,double pressure,double capacity,double moisture,double conductivity){
  long double expected[3];ideal(ksat,pressure,expected);
  double actual[3]={capacity,moisture,conductivity};
  for(int j=0;j<3;++j){long double error=fabsl((long double)actual[j]-expected[j]);maxima[j]=std::max(maxima[j],error);need(std::isfinite(actual[j])&&error<=1e-3L,"independent log-domain relation original abs1e-3");}
  need(capacity>=0,"positive storage derivative");
  need(moisture>=theta_R&&moisture<=theta_S,"residual/saturated moisture bounds");
  if(ksat>=0)need(conductivity>=0&&conductivity<=ksat*(1+1e-12),"hydraulic conductivity bounds");
  if(pressure>=0)need(capacity==0&&bits(moisture,theta_S)&&bits(conductivity,ksat),"exact saturated branch");
}
static void fixtures(){
  std::vector<double>pressures={-1e100,-1e10,-10000,-100,-10,-1,-0.731,-0.01,-0.0001,-1e-12,-1e-100,-1e-300,-0.0,0,1e-100,0.5,1,100};
  for(int j=0;j<4000;++j)pressures.push_back(-100.0+101.0*j/3999);
  for(double permeability:{0.0,1e-6,0.03125,1.0,4.0}){
    size_t count=pressures.size();std::vector<double>sat(count,permeability),cap(count+2,-777),theta(count+2,-777),conduct(count+2,-777),sc(count),st(count),sk(count);
    vanGenuchten(sat.data(),pressures.data(),cap.data()+1,theta.data()+1,conduct.data()+1,count);
    reference(sat.data(),pressures.data(),sc.data(),st.data(),sk.data(),count);
    need(cap.front()==-777&&cap.back()==-777&&theta.front()==-777&&theta.back()==-777&&conduct.front()==-777&&conduct.back()==-777,"tail/canary guards");
    for(size_t i=0;i<count;++i){
      need(bits(sc[i],cap[i+1])&&bits(st[i],theta[i+1])&&bits(sk[i],conduct[i+1]),"original reference with FP64 abs overload exact");
      math_check(sat[i],pressures[i],cap[i+1],theta[i+1],conduct[i+1]);
    }
    std::vector<double>c2(count),t2(count),k2(count);vanGenuchten(sat.data(),pressures.data(),c2.data(),t2.data(),k2.data(),count);
    for(size_t i=0;i<count;++i)need(bits(c2[i],cap[i+1])&&bits(t2[i],theta[i+1])&&bits(k2[i],conduct[i+1]),"repeat reset independent of prior outputs");
  }
  // Capacity is d(theta)/d(pressure in metres), not per-centimetre derivative.
  for(long double h:{-100.L,-10.L,-1.L,-0.1L,-0.01L,-0.001L}){
    long double delta=fabsl(h)*1e-5L,plus[3],minus[3],at[3];ideal(1,h+delta,plus);ideal(1,h-delta,minus);ideal(1,h,at);
    need(fabsl((plus[1]-minus[1])/(2*delta)-at[0])<=1e-8L,"independent finite-difference units/chain derivative");
  }
  // Explicit legacy host abs(int) truncation diagnostic; never in production.
  double p=-0.00731,ks=1,c,t,k;vanGenuchten(&ks,&p,&c,&t,&k,1);
  int truncated=::abs(static_cast<int>(p*100));
  double legacy=100*alpha*n*(1.0/n-1)*pow(alpha*truncated,n-1)*(theta_R-theta_S)*pow(pow(alpha*truncated,n)+1,1.0/n-2);
  need(c>1e-3&&legacy==0,"legacy integer-abs derivative corruption exposed");
  std::printf("Legacy host abs(int) diagnostic capacity=%g erroneous=%g; FP64 overload required\n",c,legacy);
  for(int count:{0,1,2,15,16,17,255,256,257,513}){
    std::vector<double>in(count,1),pressure(count,-0.125),c0(count),t0(count),k0(count);
    vanGenuchten(in.data(),pressure.data(),c0.data(),t0.data(),k0.data(),count);
    for(int i=0;i<count;++i)math_check(1,-0.125,c0[i],t0[i],k0[i]);
  }
}
static void validate_fields(std::vector<double>fields[8],std::uint64_t size){
  std::vector<double>sc(size),st(size),sk(size);
  reference(fields[0].data(),fields[1].data(),sc.data(),st.data(),sk.data(),size);
  for(int i=0;i<(int)size;++i){
    double expected_ks=1e-6+(1.0-1e-6)*i/(int)size,expected_psi=-100.0+101.0*i/(int)size;
    need(bits(fields[0][i],expected_ks)&&bits(fields[1][i],expected_psi),"ALL actual deterministic input FP64 source bits");
    need(bits(fields[5][i],sc[i])&&bits(fields[6][i],st[i])&&bits(fields[7][i],sk[i]),"ALL actual source CPU arrays exact fresh source reference with FP64 abs");
    need(bits(fields[2][i],sc[i])&&bits(fields[3][i],st[i])&&bits(fields[4][i],sk[i]),"ALL actual production/source CPU arrays exact");
    math_check(fields[0][i],fields[1][i],fields[2][i],fields[3][i],fields[4][i]);
  }
}
static void fullshape(){
  const int size=256*256*256;
  std::vector<double>fields[8];for(auto&field:fields)field.resize(size);
  for(int i=0;i<size;++i){fields[0][i]=1e-6+(1.0-1e-6)*i/size;fields[1][i]=-100.0+101.0*i/size;}
  reference(fields[0].data(),fields[1].data(),fields[5].data(),fields[6].data(),fields[7].data(),size);
  vanGenuchten(fields[0].data(),fields[1].data(),fields[2].data(),fields[3].data(),fields[4].data(),size);
  validate_fields(fields,size);
  std::printf("FULL SHAPE TEST ONLY 256cube/onecall all134217728 input/production/reference values; not1000-native PASS\n");
}
static void state(const char*path){
  FILE*f=std::fopen(path,"rb");if(!f)throw std::runtime_error("capture open");
  std::uint64_t h[8];
  if(std::fread(h,sizeof(h),1,f)!=1){std::fclose(f);throw std::runtime_error("capture header");}
  std::uint64_t size=1;
  bool valid=h[0]==0x564731&&h[1]==1&&h[5]>0&&h[5]<=INT_MAX&&h[7]==8;
  for(int j=2;j<=4;++j){if(!h[j]||h[j]>INT_MAX||size>std::uint64_t(INT_MAX)/h[j]){valid=false;break;}size*=h[j];}
  if(!valid||size!=h[6]){std::fclose(f);throw std::runtime_error("invalid capture dimensions/layout");}
  std::vector<double>fields[8];
  try{
    for(auto&field:fields){field.resize(size);if(std::fread(field.data(),sizeof(double),size,f)!=size)throw std::runtime_error("truncated capture");}
    if(std::fgetc(f)!=EOF||std::ferror(f))throw std::runtime_error("trailing capture");
    if(std::fclose(f)!=0){f=nullptr;throw std::runtime_error("capture close");}f=nullptr;
  }catch(...){if(f)std::fclose(f);throw;}
  validate_fields(fields,size);
  std::printf("ALL actual 8 arrays dimensions=%llu,%llu,%llu repeat=%llu values=%llu source bits and independent relations PASS\n",(unsigned long long)h[2],(unsigned long long)h[3],(unsigned long long)h[4],(unsigned long long)h[5],(unsigned long long)size*8);
}
int main(int argc,char**argv)try{
  if(argc==2&&!std::strcmp(argv[1],"--fixtures"))fixtures();
  else if(argc==2&&!std::strcmp(argv[1],"--full-shape"))fullshape();
  else if(argc==3&&!std::strcmp(argv[1],"--state"))state(argv[2]);else return 2;
  std::printf("checks=%llu failures=%llu independent_abs_C=%.12Lg theta=%.12Lg K=%.12Lg %s\n",checks,failures,maxima[0],maxima[1],maxima[2],failures?"FAIL":"PASS");
  return failures?1:0;
}catch(const std::exception&e){std::fprintf(stderr,"vanGenuchten accuracy error: %s\n",e.what());return 2;}
