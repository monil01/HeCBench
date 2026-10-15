// Test-only source control and independent two-rounding affine/RNG oracle.
#include "kernel.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
static unsigned long long checks=0,failures=0;
static long double maxerror=0;
static void need(bool ok,const char* why){++checks;if(!ok&&failures++<8)std::fprintf(stderr,"FAIL %s at%llu\n",why,checks);}
static bool exact(float a,float b){return std::memcmp(&a,&b,4)==0;}
struct Random48{
  std::uint64_t state=(std::uint64_t(8650341)<<16)|0x330e;
  double next(){state=(state*0x5deece66dULL+11)&0xffffffffffffULL;return double(state)/281474976710656.0;}
};
static float affine(float a,float b,float s){
  // Exact product of two FP32 inputs fits long-double significand here;
  // round multiplication, then independently widen and round the sum.
  float product=float((long double)s*(long double)b);
  return float((long double)a+(long double)product);
}
static void fixtures(){
  Random48 rng;srand48(8650341L);
  for(int k=0;k<100000;++k)need(rng.next()==drand48(),"independent48bitLCG");
  for(int n:{1,2,3,7,31,128,129,257,1024})for(int offset:{0,1,17})for(float scalar:{0.f,1.f,1.75f,-2.f}){
    std::vector<float>a(n+offset+2),b(a.size()),c(a.size(),-123.f),source=c;
    for(std::size_t j=0;j<a.size();++j){a[j]=float(int(j%51)-25)*.125f;b[j]=float(int(j%37)-18)*.0625f;}
    triad_kernel(a.data(),b.data(),c.data(),scalar,offset,n);
    for(int gid=0;gid<n;++gid)source[offset+gid]=a[offset+gid]+scalar*b[offset+gid];
    for(std::size_t j=0;j<c.size();++j){
      need(exact(c[j],source[j]),"original literal source expression and untouched padding");
      if(j>=std::size_t(offset)&&j<std::size_t(offset+n))need(exact(c[j],affine(a[j],b[j],scalar)),"independentwide two-rounding result");
    }
    triad_kernel(a.data(),b.data(),c.data(),scalar,offset,n);
    need(std::memcmp(c.data(),source.data(),c.size()*4)==0,"repeat physical write result");
  }
  float a[]={1,2,4},b[]={1,2,4},c[3];triad_kernel(a,b,c,1.75f,0,3);
  need(c[0]==2.75f&&c[1]==5.5f&&c[2]==11.f,"analyticknowntriad");
  std::puts("fixtures exactsource/independentaffine/LCG/offsets/canaries/repeats");
}
static void actual(const char* dir,unsigned passes){
  need(sizeof(float)==4,"FP32format");Random48 rng;
  constexpr unsigned n=4194304,half=n/2;
  std::vector<float> arrays[7];for(auto& a:arrays)a.resize(n);
  for(unsigned index=0;index<9;++index){
    unsigned tile=16384U<<index;
    char path[4096];int len=std::snprintf(path,sizeof path,"%s/case%u.bin",dir,index);
    need(len>=0&&unsigned(len)<sizeof path,"capturepath");if(failures)return;
    FILE* f=std::fopen(path,"rb");if(!f){std::perror(path);std::exit(2);}
    std::uint32_t h[7],want[7]={0x54524431,1,index,passes,n,tile,4};
    need(std::fread(h,sizeof h,1,f)==1&&std::memcmp(h,want,sizeof h)==0,"exactcase/pass/shape/tile/typeheader");
    for(auto& a:arrays)need(std::fread(a.data(),4,n,f)==n,"allactualarrayfields");
    need(std::fgetc(f)==EOF&&!std::ferror(f),"exactcapturelength");need(std::fclose(f)==0,"captureclose");
    if(failures)return;
    for(unsigned j=0;j<half;++j){
      float input=float(rng.next()*10.0);
      for(int id:{0,1,3,4}){
        need(exact(arrays[id][j],input),"ALLactualindependentRNG/inputbits");
        need(exact(arrays[id][half+j],input),"ALLactualhalfduplicatedRNG/inputbits");
      }
    }
    for(unsigned j=0;j<n;++j){
      bool even=(j/tile)%2==0;
      float result=affine(arrays[0][j],arrays[1][j],1.75f);
      need(exact(arrays[2][j],even?result:0.f),"ALLC0sourceeven-tileactionandinitialzeroinactive");
      need(exact(arrays[5][j],even?0.f:result),"ALLC1sourceodd-tileactionandinitialzeroinactive");
      need(exact(arrays[6][j],result),"ALLactualassembledfulloutputindependentrounding");
      long double ideal=(long double)arrays[0][j]+1.75L*(long double)arrays[1][j];
      long double error=std::fabs((long double)arrays[6][j]-ideal);maxerror=std::max(maxerror,error);
      need(std::isfinite(arrays[6][j])&&error<=1e-3L*std::max(1.L,std::fabs(ideal)),"independentreal-affinefixedrunbooktol");
      need(exact(arrays[6][j],arrays[6][(j+half)%n]),"originalwholehalfsymmetry");
    }
    std::printf("actual case%u tile%u all7arrays29360128fields\n",index,tile);
  }
}
int main(int argc,char**argv){
  if(argc==1)fixtures();
  else if(argc==4&&!std::strcmp(argv[1],"--check-dir"))actual(argv[2],std::strtoul(argv[3],nullptr,10));
  else if(argc==2&&!std::strcmp(argv[1],"--bad-geometry")){float a=0;triad_kernel(&a,&a,&a,1.75f,-1,1);return 2;}
  else return 2;
  std::printf("%s checks=%llu failures=%llu maxrealerror=%.12Lg\n",failures?"FAIL":"PASS",checks,failures,maxerror);return failures?1:0;
}
