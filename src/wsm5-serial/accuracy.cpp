// Validation only: literal-source arrays and independent limiting-case math.
#include <math.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <stdexcept>
#include "validation_state.h"
#include "utils.h"
#include "kernel.h"

static void read_exact(FILE *f,void *data,size_t bytes) {
  if(fread(data,1,bytes,f)!=bytes) throw std::runtime_error("Truncated capture");
}
static size_t exact_arrays(const WsmState& a,const WsmState& b) {
  size_t bad=0;
  for(int f=0;f<15;++f) for(size_t i=0;i<a.a[f].size();++i)
    bad+=memcmp(&a.a[f][i],&b.a[f][i],sizeof(float))!=0;
  return bad;
}
static size_t invalid_arrays(const WsmState& s) {
  size_t bad=0;
  for(int f=0;f<15;++f) for(size_t i=0;i<s.count(f);++i)
    bad+=!std::isfinite(s.a[f][i]);
  for(int f=0;f<15;++f) for(size_t i=s.count(f);i<s.a[f].size();++i)
    bad+=s.a[f][i]!=-12345.f;
  return bad;
}
static bool full(const char *path) {
  FILE *file=fopen(path,"rb");
  if(!file) throw std::runtime_error("Cannot open capture");
  int h[5];read_exact(file,h,sizeof(h));
  if(h[0]!=60||h[1]!=46||h[2]!=3||h[3]!=10||h[4]!=15)
    throw std::runtime_error("Unexpected original-standard header");
  size_t total_bad=0,nonfinite=0;
  for(int repeat=0;repeat<h[3];++repeat) {
    WsmState expected(h[0],h[1],h[2]),actual(h[0],h[1],h[2]);
    // No representative-column reuse: all original columns and minor steps
    // are executed afresh by the literal source reference on every repeat.
    source_step(expected,10.f);
    for(int field=0;field<15;++field)
      read_exact(file,actual.a[field].data(),actual.count(field)*sizeof(float));
    const size_t bad=exact_arrays(actual,expected);
    const size_t invalid=invalid_arrays(actual)+invalid_arrays(expected);
    total_bad+=bad;nonfinite+=invalid;
    size_t readonly_bad=0;
    for(int field:{F_PII,F_DEN,F_P,F_DELZ})
      for(size_t i=0;i<actual.count(field);++i) readonly_bad+=actual.a[field][i]!=0.001f;
    total_bad+=readonly_bad;
    printf("repeat=%d actual_values=96600 source_bit_bad=%zu readonly_bad=%zu nonfinite_or_canary_bad=%zu\n",
           repeat+1,bad,readonly_bad,invalid);
    fflush(stdout);
  }
  bool exact_size=fgetc(file)==EOF;fclose(file);
  printf("full_values=966000 total_bit_or_readonly_bad=%zu nonfinite_or_canary_bad=%zu exact_capture_size=%d\n",
         total_bad,nonfinite,exact_size);
  return !total_bad && !nonfinite && exact_size;
}

// Independent real-valued coefficient evaluation; no source transport/rate
// implementation is used to produce the following expected limiting cases.
static long double heat_capacity(long double vapor) {
  return 1004.5L*(1-vapor)+(4*461.600006103516L)*vapor;
}
static long double latent(long double temperature) {
  return 2500000.L-3472.5L*(temperature-273.149993896484L);
}
static long double saturation(long double temperature,bool ice) {
  const long double triple=273.149993896484L+0.01L;
  const long double gas=461.600006103516L;
  const long double delta=4*gas-(ice?2106.L:4190.L);
  const long double exponent=-delta/gas;
  const long double latent_at_triple=ice?2850000.L:2500000.L;
  const long double ratio=triple/temperature;
  const long double pressure=610.780029296875L*std::pow(ratio,exponent)*
    std::exp((exponent+latent_at_triple/(gas*triple))*(1-ratio));
  return 0.621750414371490L*pressure/(100000.L-pressure);
}
// Input construction only: match source float saturation to set RH exactly1
// when an analytic case needs an inactive vapor-deposition branch.
static float saturated_input(float temperature,bool ice) {
  const float triple=273.149993896484+0.01f;
  const float delta=4*461.600006103516-(ice?2106.:4190.);
  const float exponent=-delta/461.600006103516;
  const float b=exponent+(ice?2850000.:2500000.)/(461.600006103516*triple);
  const float ratio=triple/temperature;
  float pressure=610.780029296875*expf(logf(ratio)*exponent+b*(1.f-ratio));
  return 0.621750414371490*pressure/(100000.f-pressure);
}
static long double fall_speed(bool ice_snow,long double mixing,long double temperature) {
  const long double density=1,base_density=1.27999997138977L;
  long double rate,intercept,material,exponent,gamma4;
  if(ice_snow) {
    const long double intercept_factor=std::max(1.L,std::min(std::exp(0.12L*(273.149993896484L-temperature)),50000.L));
    rate=11.72L;intercept=2000000.L*intercept_factor;
    material=100;exponent=0.41L;gamma4=10.2654190601850L;
  } else {
    rate=841.9L;intercept=8000000.L;material=1000;
    exponent=0.8L;gamma4=17.8173289058329L;
  }
  const long double inverse_slope=std::pow(density*mixing/(3.14159265358979L*material*intercept),0.25L);
  return rate*gamma4/6*std::pow(inverse_slope,exponent)*std::sqrt(base_density/density);
}
static void setup(WsmState& s,int mode) {
  for(int f=0;f<15;++f) for(size_t i=0;i<s.count(f);++i) s.a[f][i]=0;
  const float temperature=mode==3?220.f:mode==6?260.f:280.f;
  for(size_t i=0;i<s.count(0);++i) {
    s.a[F_TH][i]=temperature;s.a[F_PII][i]=1;
    s.a[F_DEN][i]=1;s.a[F_P][i]=100000;s.a[F_DELZ][i]=mode==4?1e20f:1000;
    if(mode==1) s.a[F_Q][i]=0.012f;
    if(mode==2) s.a[F_QC][i]=0.0001f;
    if(mode==3) { s.a[F_Q][i]=saturated_input(temperature,true);s.a[F_QC][i]=0.00001f; }
    if(mode==4) { s.a[F_Q][i]=saturated_input(temperature,false);s.a[F_QI][i]=0.00001f; }
    if(mode==5) { s.a[F_Q][i]=saturated_input(temperature,false);s.a[F_QR][i]=0.0005f; }
    if(mode==6) { s.a[F_Q][i]=saturated_input(temperature,true);s.a[F_QS][i]=0.0001f; }
    if(mode==7) {
      s.a[F_TH][i]=245.f+(i%7)*6.f;
      s.a[F_Q][i]=0.5f*saturated_input(s.a[F_TH][i],false);
      s.a[F_QC][i]=0.001f;s.a[F_QI][i]=0.0001f;
      s.a[F_QR][i]=0.0002f;s.a[F_QS][i]=0.0001f;
    }
  }
}
static bool analytic(const WsmState& before,const WsmState& after,int mode,float dt) {
  size_t bad=0;
  if(mode<=4) for(size_t i=0;i<after.count(0);++i) {
    const long double temp=before.a[F_TH][i],vapor=before.a[F_Q][i];
    const long double capacity=heat_capacity(vapor),heat=latent(temp);
    long double expected_temp=temp,expected_vapor=vapor,cloud=before.a[F_QC][i],crystal=before.a[F_QI][i];
    if(mode==1) {
      const long double sat=saturation(temp,false);
      const long double condensed=(vapor-sat)/(1+heat*heat*sat/(461.600006103516L*capacity*temp*temp));
      expected_vapor-=condensed;cloud=condensed;expected_temp+=condensed*heat/capacity;
    }
    if(mode==2) { expected_vapor+=cloud;expected_temp-=cloud*heat/capacity;cloud=0; }
    if(mode==3) { crystal=cloud;expected_temp+=(2850000.L-heat)*cloud/capacity;cloud=0; }
    if(mode==4) {
      expected_temp-=350000.L*crystal/capacity;cloud=crystal;crystal=0;
      const long double sat=saturation(expected_temp,false);
      const long double condensed=(vapor-sat)/(1+heat*heat*sat/(461.600006103516L*capacity*expected_temp*expected_temp));
      expected_vapor-=condensed;cloud+=condensed;expected_temp+=condensed*heat/capacity;
    }
    bad+=std::fabs(after.a[F_TH][i]-expected_temp)>0.0005L;
    bad+=std::fabs(after.a[F_Q][i]-expected_vapor)>1e-7L;
    bad+=std::fabs(after.a[F_QC][i]-cloud)>1e-7L;
    bad+=std::fabs(after.a[F_QI][i]-crystal)>1e-7L;
    long double initial=0,final=0;
    for(int f=F_Q;f<=F_QS;++f) { initial+=before.a[f][i];final+=after.a[f][i]; }
    bad+=std::fabs(initial-final)>1e-8L;
  }
  if(mode==5||mode==6) {
    const int species=mode==5?F_QR:F_QS;
    const long double initial=before.a[species][0];
    const long double speed=fall_speed(mode==6,initial,before.a[F_TH][0]);
    for(int y=0;y<after.ny;++y) for(int x=0;x<after.nx;++x) {
      long double lost=0;
      for(int z=0;z<after.nz;++z) {
        const size_t i=((size_t)y*after.nz+z)*after.nx+x;
        const long double expected=z==after.nz-1?initial*(1-speed*dt/1000):initial;
        bad+=std::fabs(after.a[species][i]-expected)>1e-9L;
        lost+=1000*((long double)before.a[species][i]-after.a[species][i]);
      }
      const size_t i=(size_t)y*after.nx+x;
      const long double flux=initial*speed*dt;
      bad+=std::fabs(after.a[F_RAINNCV][i]-flux)>1e-8L;
      bad+=std::fabs(lost-after.a[F_RAINNCV][i])>1e-7L;
      if(mode==6) bad+=std::fabs(after.a[F_SNOWNCV][i]-flux)>1e-8L;
      else bad+=after.a[F_SNOWNCV][i]!=0;
    }
  }
  printf("analytic_mode=%d bad=%zu\n",mode,bad);
  return !bad;
}
static bool fixtures() {
  bool ok=true;
  const int shapes[3][3]={{1,1,3},{9,10,3},{11,7,4}};
  for(const auto& shape:shapes) for(int mode=0;mode<8;++mode) {
    WsmState actual(shape[0],shape[1],shape[2]),expected(shape[0],shape[1],shape[2]);
    setup(actual,mode);setup(expected,mode);
    const WsmState initial=actual;
    const float dt=mode==5||mode==6?0.1f:10.f;
    wsm(STATE_ARGUMENTS(actual,dt));source_step(expected,dt);
    const size_t source_bad=exact_arrays(actual,expected),invalid=invalid_arrays(actual);
    bool math=analytic(initial,actual,mode,dt);
    for(int f:{F_PII,F_DEN,F_P,F_DELZ})
      for(size_t i=0;i<actual.count(f);++i) math &= actual.a[f][i]==initial.a[f][i];
    for(int f=F_QC;f<=F_QS;++f)
      for(size_t i=0;i<actual.count(f);++i) math &= actual.a[f][i]>=0;
    printf("fixture=%dx%dx%d mode=%d source_bit_bad=%zu invalid_or_canary_bad=%zu math=%s\n",
           actual.nx,actual.ny,actual.nz,mode,source_bad,invalid,math?"PASS":"FAIL");
    ok &= !source_bad && !invalid && math;
  }
  // Minor cloud integration has multiple substeps only for large delt.
  WsmState a(9,10,3),b(9,10,3);setup(a,0);setup(b,0);
  wsm(STATE_ARGUMENTS(a,360.f));source_step(b,360.f);
  ok &= !exact_arrays(a,b) && !invalid_arrays(a) && analytic(b,a,0,360.f);
  return ok;
}
int main(int argc,char **argv) {
  try { bool ok=argc==2?full(argv[1]):fixtures();puts(ok?"accuracy PASS":"accuracy FAIL");return ok?0:1; }
  catch(const std::exception& e) { fprintf(stderr,"%s\n",e.what());return 1; }
}
