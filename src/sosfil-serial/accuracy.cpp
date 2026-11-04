#define SOSFIL_NO_MAIN
#include "main.cpp"
#include <vector>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cmath>

static unsigned long long checks=0;
static void require(bool yes,const char *what) {
  ++checks;if(!yes){fprintf(stderr,"FAIL %s check%llu\n",what,checks);exit(1);}
}
struct RawState {
  uint32_t h[8];
  std::vector<unsigned char> sos,zi,x,ref;
};
static RawState read_state(const char *dir,unsigned width,unsigned step) {
  char path[4096];int len=snprintf(path,sizeof(path),"%s/state-%u-%u.bin",dir,width,step);
  require(len>0 && len<(int)sizeof(path),"state filename");
  FILE *f=fopen(path,"rb");require(f,"open state");
  RawState result;
  require(fread(result.h,sizeof(result.h),1,f)==1,"read state header");
  const auto *h=result.h;
  require(h[0]==0x534f5331 && h[1]==width && h[2]==step && h[3]>0 &&
          h[4]>0 && h[4]<=8 && h[5]>=64 && h[5]<=1000000 && h[6]==64 && h[7]==2,"state source schema");
  result.sos.resize((size_t)width*384);
  result.zi.resize((size_t)width*h[4]*128);
  result.x.resize((size_t)width*h[4]*h[5]);result.ref.resize(result.x.size());
  for(auto *bytes:{&result.sos,&result.zi,&result.x,&result.ref})
    require(fread(bytes->data(),1,bytes->size(),f)==bytes->size(),"read every state field");
  require(fgetc(f)==EOF,"exact state length");fclose(f);
  return result;
}
static void fixtures_float() {
  using T=float;
  unsigned cases=0;
  for(int signals:{1,2,8})for(int samples:{64,65,127,129,257})for(int mode=0;mode<5;++mode) {
    const int sections=64;
    std::vector<T> coefficients(sections*6,0),zi(signals*sections*2,0);
    std::vector<T> x(signals*samples),gold,initial;
    for(int i=0;i<signals*samples;++i)x[i]=(T)((i%23)-11)/16;
    for(int s=0;s<sections;++s) {
      coefficients[s*6+3]=1;
      if(mode==0 || mode==1)coefficients[s*6]=1;
      if(mode==2)coefficients[s*6+1]=1;
      if(mode==3) {
        coefficients[s*6]=.5;coefficients[s*6+1]=.125;coefficients[s*6+2]=.0625;
        coefficients[s*6+4]=-.25;coefficients[s*6+5]=.125;
      }
      if(mode==4)for(int k=0;k<6;++k)coefficients[s*6+k]=1;
    }
    if(mode==1 || mode==4)std::fill(zi.begin(),zi.end(),(T)1);
    initial=x;gold=x;
    for(int repeat=1;repeat<=4;++repeat) {
      sosfilt<T,1472>(signals,samples,64,2,coefficients.data(),zi.data(),x.data());
      reference<T>(signals,samples,64,2,coefficients.data(),zi.data(),gold.data());
      require(std::memcmp(x.data(),gold.data(),x.size()*sizeof(T))==0,"all original CPU source output bits");
      for(T v:x)require(std::isfinite(v),"finite fixture output");
      if(mode==0)require(x==initial,"identity section closed form");
      if(mode==2) {
        for(int sig=0;sig<signals;++sig)for(int n=0;n<samples;++n) {
          int source=n-64*repeat;
          T expected=source>=0?initial[sig*samples+source]:0;
          require(x[sig*samples+n]==expected,"64-stage unit delay closed form");
        }
      }
      if(mode==4) {
        for(int sig=0;sig<signals;++sig)for(int n=0;n<samples;++n) {
          const int period[3]={1,0,-1};
          long double expected=(long double)initial[sig*samples+n]+repeat*period[n%3];
          require(fabsl((long double)x[sig*samples+n]-expected)<=1e-4L+1e-4L*fabsl(expected),
                  "64section unitpole period3 initial-state response");
        }
      }
    }
    if(mode==3) {
      std::vector<long double> math(initial.begin(),initial.end());
      for(int repeat=0;repeat<4;++repeat) {
        // Independent conventional direct-form-I cascade, zero initial state.
        // Source pipeline delay is removed by itsload/unload phases.
        for(int sig=0;sig<signals;++sig)for(int sec=0;sec<64;++sec) {
          long double u1=0,u2=0,y1=0,y2=0;
          for(int n=0;n<samples;++n) {
            size_t index=(size_t)sig*samples+n;long double u=math[index];
            long double y=.5L*u+.125L*u1+.0625L*u2+.25L*y1-.125L*y2;
            math[index]=y;u2=u1;u1=u;y2=y1;y1=y;
          }
        }
      }
      for(size_t i=0;i<x.size();++i)
        require(fabsl((long double)x[i]-math[i])<=1e-4L+1e-4L*fabsl(math[i]),"independent wide DFI cascade");
    }
    ++cases;
  }
  std::printf("PASS float %u source/identity/delay/prefill-period3/wideDFI cases\n",cases);
}
static int actual_float(const char *dir) {
  using T=float;
  RawState initial=read_state(dir,sizeof(T),0),warm=read_state(dir,sizeof(T),30);
  const unsigned signals=initial.h[4],samples=initial.h[5],repeat=initial.h[3];
  RawState final=read_state(dir,sizeof(T),30u+repeat);
  require(std::equal(initial.h+3,initial.h+8,warm.h+3) &&
          std::equal(initial.h+3,initial.h+8,final.h+3),"all snapshot geometry/repetitions");
  size_t count=(size_t)signals*samples;
  std::vector<T> sos(384),zi(signals*128),input(count),expected(count),actual(count),warmref(count);
  std::memcpy(sos.data(),initial.sos.data(),initial.sos.size());
  std::memcpy(zi.data(),initial.zi.data(),initial.zi.size());
  std::memcpy(input.data(),initial.x.data(),initial.x.size());
  std::memcpy(expected.data(),warm.ref.data(),warm.ref.size());
  std::memcpy(warmref.data(),warm.ref.data(),warm.ref.size());
  std::memcpy(actual.data(),final.x.data(),final.x.size());
  require(warm.x==warm.ref,"whole30warm native/originalCPU output exact");
  require(initial.x==initial.ref,"whole initial arrays exact");
  require(final.ref==warm.ref,"final reference remains source30warm");
  require(initial.sos==warm.sos && initial.sos==final.sos &&
          initial.zi==warm.zi && initial.zi==final.zi,"all source coefficient/state inputs readonly");
  for(T x:sos)require(x==1,"original all1coefficients");
  for(T x:zi)require(x==1,"original all1initialstates");
  for(unsigned sig=0;sig<signals;++sig)for(unsigned n=0;n<samples;++n) {
    T exact=(T)std::sin(2*3.14*(sig+1+n));
    require(input[(size_t)sig*samples+n]==exact,"all actual original sin input bits");
  }
  for(unsigned r=0;r<repeat;++r) {
    reference<T>(signals,samples,64,2,sos.data(),zi.data(),expected.data());
    if((r+1)%10==0){printf("float original source final replay %u/%u\n",r+1,repeat);fflush(stdout);}
  }
  size_t bit_differences=0,ideal_bad_warm=0,ideal_bad_final=0;
  long double worst_warm=0,worst_final=0;
  for(size_t i=0;i<count;++i) {
    ++checks;if(std::memcmp(&actual[i],&expected[i],sizeof(T)))++bit_differences;
    require(std::isfinite(actual[i]) && std::isfinite(warmref[i]),"whole native final/warm finite");
    const int period[3]={1,0,-1};
    int n=i%samples;
    long double ew=(long double)input[i]+30.L*period[n%3];
    long double ef=(long double)input[i]+(30.L+repeat)*period[n%3];
    long double dw=fabsl((long double)warmref[i]-ew),df=fabsl((long double)actual[i]-ef);
    worst_warm=std::max(worst_warm,dw);worst_final=std::max(worst_final,df);
    ideal_bad_warm+=dw>1e-4L+1e-4L*fabsl(ew);
    ideal_bad_final+=df>1e-4L+1e-4L*fabsl(ef);
  }
  require(bit_differences==0,"ALL final actual output scalar bits original source CPU");
  printf("SOURCE PASS float signals%u samples%u repeats%u actual%zu bitdifferences%zu\n",
         signals,samples,repeat,count,bit_differences);
  printf("IDEAL PERIOD3 ASSESSMENT float warm_bad=%zu final_bad=%zu maxwarm=%.12Lg maxfinal=%.12Lg fixedatol1e-4/rtol1e-4; no precision/tolerance change\n",
         ideal_bad_warm,ideal_bad_final,worst_warm,worst_final);
  return ideal_bad_warm || ideal_bad_final ? 2:0;
}

static void fixtures_double() {
  using T=double;
  unsigned cases=0;
  for(int signals:{1,2,8})for(int samples:{64,65,127,129,257})for(int mode=0;mode<5;++mode) {
    const int sections=64;
    std::vector<T> coefficients(sections*6,0),zi(signals*sections*2,0);
    std::vector<T> x(signals*samples),gold,initial;
    for(int i=0;i<signals*samples;++i)x[i]=(T)((i%23)-11)/16;
    for(int s=0;s<sections;++s) {
      coefficients[s*6+3]=1;
      if(mode==0 || mode==1)coefficients[s*6]=1;
      if(mode==2)coefficients[s*6+1]=1;
      if(mode==3) {
        coefficients[s*6]=.5;coefficients[s*6+1]=.125;coefficients[s*6+2]=.0625;
        coefficients[s*6+4]=-.25;coefficients[s*6+5]=.125;
      }
      if(mode==4)for(int k=0;k<6;++k)coefficients[s*6+k]=1;
    }
    if(mode==1 || mode==4)std::fill(zi.begin(),zi.end(),(T)1);
    initial=x;gold=x;
    for(int repeat=1;repeat<=4;++repeat) {
      sosfilt<T,1472>(signals,samples,64,2,coefficients.data(),zi.data(),x.data());
      reference<T>(signals,samples,64,2,coefficients.data(),zi.data(),gold.data());
      require(std::memcmp(x.data(),gold.data(),x.size()*sizeof(T))==0,"all original CPU source output bits");
      for(T v:x)require(std::isfinite(v),"finite fixture output");
      if(mode==0)require(x==initial,"identity section closed form");
      if(mode==2) {
        for(int sig=0;sig<signals;++sig)for(int n=0;n<samples;++n) {
          int source=n-64*repeat;
          T expected=source>=0?initial[sig*samples+source]:0;
          require(x[sig*samples+n]==expected,"64-stage unit delay closed form");
        }
      }
      if(mode==4) {
        for(int sig=0;sig<signals;++sig)for(int n=0;n<samples;++n) {
          const int period[3]={1,0,-1};
          long double expected=(long double)initial[sig*samples+n]+repeat*period[n%3];
          require(fabsl((long double)x[sig*samples+n]-expected)<=1e-4L+1e-4L*fabsl(expected),
                  "64section unitpole period3 initial-state response");
        }
      }
    }
    if(mode==3) {
      std::vector<long double> math(initial.begin(),initial.end());
      for(int repeat=0;repeat<4;++repeat) {
        // Independent conventional direct-form-I cascade, zero initial state.
        // Source pipeline delay is removed by itsload/unload phases.
        for(int sig=0;sig<signals;++sig)for(int sec=0;sec<64;++sec) {
          long double u1=0,u2=0,y1=0,y2=0;
          for(int n=0;n<samples;++n) {
            size_t index=(size_t)sig*samples+n;long double u=math[index];
            long double y=.5L*u+.125L*u1+.0625L*u2+.25L*y1-.125L*y2;
            math[index]=y;u2=u1;u1=u;y2=y1;y1=y;
          }
        }
      }
      for(size_t i=0;i<x.size();++i)
        require(fabsl((long double)x[i]-math[i])<=1e-4L+1e-4L*fabsl(math[i]),"independent wide DFI cascade");
    }
    ++cases;
  }
  std::printf("PASS double %u source/identity/delay/prefill-period3/wideDFI cases\n",cases);
}
static int actual_double(const char *dir) {
  using T=double;
  RawState initial=read_state(dir,sizeof(T),0),warm=read_state(dir,sizeof(T),30);
  const unsigned signals=initial.h[4],samples=initial.h[5],repeat=initial.h[3];
  RawState final=read_state(dir,sizeof(T),30u+repeat);
  require(std::equal(initial.h+3,initial.h+8,warm.h+3) &&
          std::equal(initial.h+3,initial.h+8,final.h+3),"all snapshot geometry/repetitions");
  size_t count=(size_t)signals*samples;
  std::vector<T> sos(384),zi(signals*128),input(count),expected(count),actual(count),warmref(count);
  std::memcpy(sos.data(),initial.sos.data(),initial.sos.size());
  std::memcpy(zi.data(),initial.zi.data(),initial.zi.size());
  std::memcpy(input.data(),initial.x.data(),initial.x.size());
  std::memcpy(expected.data(),warm.ref.data(),warm.ref.size());
  std::memcpy(warmref.data(),warm.ref.data(),warm.ref.size());
  std::memcpy(actual.data(),final.x.data(),final.x.size());
  require(warm.x==warm.ref,"whole30warm native/originalCPU output exact");
  require(initial.x==initial.ref,"whole initial arrays exact");
  require(final.ref==warm.ref,"final reference remains source30warm");
  require(initial.sos==warm.sos && initial.sos==final.sos &&
          initial.zi==warm.zi && initial.zi==final.zi,"all source coefficient/state inputs readonly");
  for(T x:sos)require(x==1,"original all1coefficients");
  for(T x:zi)require(x==1,"original all1initialstates");
  for(unsigned sig=0;sig<signals;++sig)for(unsigned n=0;n<samples;++n) {
    T exact=(T)std::sin(2*3.14*(sig+1+n));
    require(input[(size_t)sig*samples+n]==exact,"all actual original sin input bits");
  }
  for(unsigned r=0;r<repeat;++r) {
    reference<T>(signals,samples,64,2,sos.data(),zi.data(),expected.data());
    if((r+1)%10==0){printf("double original source final replay %u/%u\n",r+1,repeat);fflush(stdout);}
  }
  size_t bit_differences=0,ideal_bad_warm=0,ideal_bad_final=0;
  long double worst_warm=0,worst_final=0;
  for(size_t i=0;i<count;++i) {
    ++checks;if(std::memcmp(&actual[i],&expected[i],sizeof(T)))++bit_differences;
    require(std::isfinite(actual[i]) && std::isfinite(warmref[i]),"whole native final/warm finite");
    const int period[3]={1,0,-1};
    int n=i%samples;
    long double ew=(long double)input[i]+30.L*period[n%3];
    long double ef=(long double)input[i]+(30.L+repeat)*period[n%3];
    long double dw=fabsl((long double)warmref[i]-ew),df=fabsl((long double)actual[i]-ef);
    worst_warm=std::max(worst_warm,dw);worst_final=std::max(worst_final,df);
    ideal_bad_warm+=dw>1e-4L+1e-4L*fabsl(ew);
    ideal_bad_final+=df>1e-4L+1e-4L*fabsl(ef);
  }
  require(bit_differences==0,"ALL final actual output scalar bits original source CPU");
  printf("SOURCE PASS double signals%u samples%u repeats%u actual%zu bitdifferences%zu\n",
         signals,samples,repeat,count,bit_differences);
  printf("IDEAL PERIOD3 ASSESSMENT double warm_bad=%zu final_bad=%zu maxwarm=%.12Lg maxfinal=%.12Lg fixedatol1e-4/rtol1e-4; no precision/tolerance change\n",
         ideal_bad_warm,ideal_bad_final,worst_warm,worst_final);
  return ideal_bad_warm || ideal_bad_final ? 2:0;
}

int main(int argc,char **argv) {
  if(argc==1) {
    fixtures_float();fixtures_double();
    printf("PASS %llu controlled source/mathematical checks\n",checks);
    return 0;
  }
  if(argc==2) {
    int a=actual_float(argv[1]),b=actual_double(argv[1]);
    printf("All actual source fields passed; independent ideal assessment exits%d/%d\n",a,b);
    return a||b?2:0;
  }
  return 1;
}
