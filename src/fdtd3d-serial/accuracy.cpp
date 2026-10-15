// Validation only. Direct source-arithmetic control and an independent
// wide-precision weighted-neighbor model; never linked into production.
#include "FDTD3dGPU.h"
#include "FDTD3dReference.h"
#include <vector>
#include <cmath>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <algorithm>
#include <limits>
extern "C" int shrLog(const char*,...){return 0;}
extern "C" int shrLogEx(int,int,const char*,...){return 0;}
static uint64_t checks=0;
static long double worst=0;
static std::vector<float> source_control(const std::vector<float>&input,const float*c,int x,int y,int z,int steps){
  int sx=x+8,sy=sx*(y+8);std::vector<float>a=input,b=input;
  for(int t=0;t<steps;++t){
    for(int iz=4;iz<z+4;++iz)for(int iy=4;iy<y+4;++iy)for(int ix=4;ix<x+4;++ix){
      int p=iz*sy+iy*sx+ix;float value=c[0]*a[p];
      for(int r=1;r<=4;++r)value+=c[r]*(a[p+r*sy]+a[p-r*sy]+a[p-r*sx]+a[p+r*sx]+a[p-r]+a[p+r]);
      b[p]=value;
    }
    a.swap(b);
  }
  return a;
}
static std::vector<long double> independent(const std::vector<float>&input,const float*c,int x,int y,int z,int steps){
  const int sx=x+8,sy=sx*(y+8),axes[3]={1,sx,sy};
  std::vector<long double>a(input.begin(),input.end()),b=a;
  for(int t=0;t<steps;++t){
    for(int iz=4;iz<z+4;++iz)for(int iy=4;iy<y+4;++iy)for(int ix=4;ix<x+4;++ix){
      int p=iz*sy+iy*sx+ix;long double sum=(long double)c[0]*a[p];
      // Different traversal and grouping: sum each signed offset separately.
      for(int axis:axes)for(int r=4;r>=1;--r)for(int sign:{-1,1})sum+=(long double)c[r]*a[p+sign*r*axis];
      b[p]=sum;
    }
    a.swap(b);
  }
  return a;
}
static void fields(const std::vector<float>&input,const float*c,const std::vector<float>&actual,const std::vector<float>&host,int x,int y,int z,int steps){
  const auto source=source_control(input,c,x,y,z,steps);
  assert(source.size()==actual.size()&&memcmp(source.data(),actual.data(),source.size()*sizeof(float))==0);
  auto math=independent(input,c,x,y,z,steps);
  for(size_t i=0;i<math.size();++i){
    assert(std::isfinite(actual[i])&&std::isfinite(host[i]));
    long double err=fabsl(actual[i]-math[i])/fmaxl(1,fabsl(math[i]));worst=fmaxl(worst,err);
    assert(err<=1e-4L);
    assert(fabsl((long double)host[i]-actual[i])<=1e-4L*fmaxl(1,fabsl(host[i])));
    ++checks;
  }
}
static void fixture(int x,int y,int z,int steps,int mode){
  size_t count=size_t(x+8)*(y+8)*(z+8);std::vector<float>input(count),actual(count),host(count);
  float c[5]={.1f,.1f,.1f,.1f,.1f};uint32_t random=1234;
  for(size_t i=0;i<count;++i){random=1664525*random+1013904223;input[i]=mode==1?2.0f:float(int(random>>24)-128)/128;}
  if(mode==2)std::fill(c,c+5,0);
  if(mode==3){std::fill(c,c+5,0);c[0]=1;}
  if(mode==4){std::fill(input.begin(),input.end(),0);input[size_t(z/2+4)*(x+8)*(y+8)+(y/2+4)*(x+8)+x/2+4]=1;std::fill(c,c+5,0);c[1]=1;}
  assert(fdtdGPU(actual.data(),input.data(),c,x,y,z,4,steps,0,nullptr));
  assert(fdtdReference(host.data(),input.data(),c,x,y,z,4,steps));
  fields(input,c,actual,host,x,y,z,steps);
  if(mode==3)assert(memcmp(input.data(),actual.data(),count*sizeof(float))==0);
}
static void dump(const char*path){
  FILE*f=fopen(path,"rb");assert(f);uint32_t h[8];assert(fread(h,sizeof(h),1,f)==1&&h[0]==0x46445431u&&h[4]==4&&h[7]==5);
  int x=h[1],y=h[2],z=h[3],steps=h[5];size_t n=size_t(x+8)*(y+8)*(z+8);assert(n==h[6]&&steps>0);
  float c[5];std::vector<float>input(n),host(n),actual(n);
  assert(fread(c,sizeof(c),1,f)==1&&fread(input.data(),sizeof(float),n,f)==n&&fread(host.data(),sizeof(float),n,f)==n&&fread(actual.data(),sizeof(float),n,f)==n&&fgetc(f)==EOF);fclose(f);
  for(float v:c)assert(v==.1f);
  srand(0);for(float v:input){float expected=(float)rand()/(float)RAND_MAX;assert(memcmp(&v,&expected,sizeof(float))==0);++checks;}
  fields(input,c,actual,host,x,y,z,steps);
  printf("PASS actualfullfield dims=%d,%d,%d steps=%d volume=%zu allRNG/sourceGPUorder-bitexact/sourcehost/native1e-4/independentwide-math checks=%llu worstscaled=%Lg\n",x,y,z,steps,n,(unsigned long long)checks,worst);
}
int main(int argc,char**argv){
  if(argc==2){dump(argv[1]);return 0;}
  const int shapes[][3]={{1,1,1},{3,5,2},{31,7,3},{32,8,4},{33,9,5},{63,15,7},{64,16,9},{65,17,3}};
  for(const auto&s:shapes)for(int steps:{1,2,3,7})for(int mode=0;mode<5;++mode)fixture(s[0],s[1],s[2],steps,mode);
  fixture(32,8,5,90,1);
  std::vector<float>a(729,-1),b=a;int center=4*81+4*9+4;
  b[center]=-2;assert(!compareData(b.data(),a.data(),1,1,1,4,1e-4f));
  b[center]=std::numeric_limits<float>::quiet_NaN();assert(!compareData(b.data(),a.data(),1,1,1,4,1e-4f));
  float c[5]={};assert(!fdtdGPU(a.data(),b.data(),c,1,1,1,3,1,0,nullptr));assert(!fdtdGPU(a.data(),b.data(),c,0,1,1,4,1,0,nullptr));
  printf("PASS 161stencil-shape-mode-stepfixtures/allfullhalos/identity/zero/impulse/90steps/negativeNaNcontrols checks=%llu worstscaled=%Lg unchanged1e-4\n",(unsigned long long)checks,worst);
}
