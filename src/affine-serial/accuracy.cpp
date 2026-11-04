// Independent geometry and exact rounded-operation mathematics, test-only.
#include "kernel.h"
#include "reference.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
static uint64_t checks=0;
static void require(bool b,const char*s){++checks;if(!b)throw std::runtime_error(s);}
// Correctly rounded binary32 elementary operations evaluated via long double.
// Used only to model the specified quantized transform, never production.
static float add(float a,float b){return float((long double)a+b);}
static float mul(float a,float b){return float((long double)a*b);}
struct Coordinate {float u,v;int m,n,kind;};
static Coordinate coordinate(int x,int y){
  // Solve the known triangular transform analytically: inverse [4/sqrt3,0;
  // -2/sqrt3,2]. This is not source's trig/matrix inversion implementation.
  float k=float(4.L/sqrtl(3.L));
  float u=add(mul(k,float(x-256)),256.f);
  float v=add(add(mul(-k*.5f,float(x-256)),float(2*(y-256))),256.f);
  int m=floorl((long double)u),n=floorl((long double)v);
  int kind=(m>=0&&m<511&&n>=0&&n<511)?0:((m==511&&n>=0&&n<=511)||(n==511&&m>=0&&m<=511)?1:2);
  return {u,v,m,n,kind};
}
static unsigned short mathematical_pixel(const std::vector<unsigned short>&src,int x,int y){
  Coordinate p=coordinate(x,y);if(p.kind==2)return 1;if(p.kind==1)return src[p.n*512+p.m];
  float u=add(p.u,-float(p.m)),v=add(p.v,-float(p.n));
  float top=add(mul(add(1,-u),src[p.n*512+p.m]),mul(u,src[p.n*512+p.m+1]));
  float bottom=add(mul(add(1,-u),src[(p.n+1)*512+p.m]),mul(u,src[(p.n+1)*512+p.m+1]));
  float gray=add(mul(add(1,-v),top),mul(v,bottom));
  require(std::isfinite(gray)&&gray>=0&&gray<65536,"defined unsigned-short quantization range");
  return static_cast<unsigned short>(floorl((long double)gray));
}
static uint64_t compare_math(const std::vector<unsigned short>&src,const std::vector<unsigned short>&actual){
  uint64_t classes[3]={0,0,0},ideal_outside=0;long double maxcoord=0,maxgray=0;int maxquant=0;
  for(int y=0;y<512;++y)for(int x=0;x<512;++x){
    Coordinate p=coordinate(x,y);++classes[p.kind];
    require(actual[y*512+x]==mathematical_pixel(src,x,y),"every actual pixel independent rounded geometry/interpolation/truncation");
    long double u=256+(4.L/sqrtl(3.L))*(x-256),v=256-(2.L/sqrtl(3.L))*(x-256)+2*(y-256);
    maxcoord=std::max(maxcoord,std::max(fabsl(u-p.u),fabsl(v-p.v)));
    int m=floorl(u),n=floorl(v);int kind=(m>=0&&m<511&&n>=0&&n<511)?0:((m==511&&n>=0&&n<=511)||(n==511&&m>=0&&m<=511)?1:2);
    require(kind==p.kind&&m==p.m&&n==p.n,"all analytic source-neighbor index/border classifications");
    long double gray=1;
    if(kind==1)gray=src[n*512+m];
    if(kind==0){long double a=u-m,b=v-n;
      // Four barycentric weights, algebraically independent of source nesting.
      gray=(1-a)*(1-b)*src[n*512+m]+a*(1-b)*src[n*512+m+1]+(1-a)*b*src[(n+1)*512+m]+a*b*src[(n+1)*512+m+1];
    }
    int quant=floorl(gray);maxquant=std::max(maxquant,std::abs(int(actual[y*512+x])-quant));
    maxgray=std::max(maxgray,fabsl((long double)actual[y*512+x]-gray));
    // Unrounded geometric ideal is diagnostic, not falsely called FP32 spec.
    if(fabsl((long double)actual[y*512+x]-quant)>1e-3L*std::max(1,quant))++ideal_outside;
    if(kind==0){unsigned short lo=65535,hi=0;for(int dy=0;dy<2;++dy)for(int dx=0;dx<2;++dx){lo=std::min(lo,src[(n+dy)*512+m+dx]);hi=std::max(hi,src[(n+dy)*512+m+dx]);}
      require(actual[y*512+x]>=lo&&actual[y*512+x]<=hi,"bilinear convex-hull range");}
  }
  std::printf("independent exact FP32 rounded-coordinate/interpolation/uint16 model all262144 pixels PASS; classes(interior,border,WHITE1)=(%llu,%llu,%llu)\n",(unsigned long long)classes[0],(unsigned long long)classes[1],(unsigned long long)classes[2]);
  std::printf("continuous analytic diagnostic max_coordinate_error=%.12Lg max_pretruncation_error=%.12Lg max_integer_difference=%d outside_runbook_relative1e-3=%llu (not asserted continuous-image PASS)\n",maxcoord,maxgray,maxquant,(unsigned long long)ideal_outside);
  return ideal_outside;
}
static std::vector<unsigned short> read_image(const char*path){
  std::ifstream f(path,std::ios::binary);require(bool(f),"image exists");std::vector<unsigned short> a(512*512);f.read(reinterpret_cast<char*>(a.data()),a.size()*2);require(bool(f),"complete RAW read");return a;
}
static void exact(const std::vector<unsigned short>&a,const std::vector<unsigned short>&b,const char*s){for(size_t i=0;i<a.size();++i)require(a[i]==b[i],s);}
static void fixtures(){
  std::vector<unsigned short> src(512*512),out(src.size()),ref(src.size());
  for(int fixture=0;fixture<7;++fixture){
    for(int y=0;y<512;++y)for(int x=0;x<512;++x){
      unsigned short v=0;
      if(fixture==1)v=73;
      if(fixture==2)v=65535;
      if(fixture==3)v=x;
      if(fixture==4)v=y;
      if(fixture==5)v=3*x+5*y;
      if(fixture==6)v=((x==0||x==511||y==0||y==511)?32768:((x==256&&y==256)?65535:0));
      src[y*512+x]=v;
    }
    affine_kernel(src.data(),out.data());affine_reference(src.data(),ref.data());exact(out,ref,"every fixture original CPU pixel");compare_math(src,out);
    require(out[256*512+256]==src[256*512+256],"exact image center invariant");
    require(out[0]==1&&out[511]==1&&out[511*512]==1&&out.back()==1,"outside corners WHITE is1 not65535");
    std::vector<unsigned short> again(out.size());affine_kernel(src.data(),again.data());exact(out,again,"repeat overwrites same full image, no feedback/pingpong");
  }
}
static uint64_t image(const char*input,const char*output){
  auto src=read_image(input);std::vector<unsigned short> expected(src.size()),actual(src.size());
  affine_reference(src.data(),expected.data());
  if(output)actual=read_image(output);else affine_kernel(src.data(),actual.data());
  exact(actual,expected,"all actual source CPU output pixels exact");return compare_math(src,actual);
}
static uint64_t state(const char*path,const char*input){
  std::ifstream in(path,std::ios::binary);require(bool(in),"actual state exists");uint64_t h[6];in.read(reinterpret_cast<char*>(h),sizeof(h));
  require(bool(in)&&h[0]==0x414646494e45ULL&&h[1]==512&&h[2]==512&&h[3]>0&&h[4]==16&&h[5]==3,"actual shape/repeat header");
  std::vector<unsigned short> src(512*512),out(src.size()),ref(src.size());for(auto*p:{src.data(),out.data(),ref.data()}){in.read(reinterpret_cast<char*>(p),src.size()*2);require(bool(in),"all state arrays present");}
  char extra;require(!in.read(&extra,1),"exact stateEOF");exact(src,read_image(input),"all actual input bytes authentic source dataset");exact(out,ref,"actual native and actual source CPU all pixels");
  affine_reference(src.data(),ref.data());exact(out,ref,"independent source CPU replay actual native output");uint64_t outside=compare_math(src,out);
  std::printf("actual native iterations=%llu full input/sourceCPU/output arrays PASS\n",(unsigned long long)h[3]);
  return outside;
}
int main(int argc,char**argv)try{
  if(argc==1||(argc==2&&std::string(argv[1])=="--fixtures"))fixtures();
  else if(argc==3&&std::string(argv[1])=="--image")image(argv[2],nullptr);
  else if(argc==4&&std::string(argv[1])=="--output")image(argv[2],argv[3]);
  else if(argc==4&&std::string(argv[1])=="--state")state(argv[2],argv[3]);
  else if((argc==3&&std::string(argv[1])=="--ideal-image")||(argc==4&&std::string(argv[1])=="--ideal-state")){
    uint64_t outside=argc==3?image(argv[2],nullptr):state(argv[2],argv[3]);
    if(outside){std::printf("CONTINUOUS_IDEAL_LIMIT outside=%llu exit2; source/quantized-math exact, NOT continuous-ideal PASS\n",(unsigned long long)outside);return 2;}
  }
  else throw std::invalid_argument("accuracy [--fixtures|--image input|--output input output|--state state input|--ideal-image input|--ideal-state state input]");
  std::printf("checks=%llu PASS\n",(unsigned long long)checks);return 0;
}catch(const std::exception&e){std::fprintf(stderr,"accuracy FAIL: %s checks=%llu\n",e.what(),(unsigned long long)checks);return 1;}
