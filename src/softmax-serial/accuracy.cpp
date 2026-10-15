#include "kernel.h"
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
static unsigned long long checks=0,failures=0,rows_checked=0;
static long double max_abs=0,max_mass=0;
static void need(bool ok,const char* why){++checks;if(!ok&&failures++<8)std::fprintf(stderr,"FAIL %s at%llu\n",why,checks);}
static bool bits(float a,float b){return std::memcmp(&a,&b,4)==0;}
struct Rng {
  std::uint32_t s[31];int front=3,rear=0;
  Rng(){s[0]=2;for(int i=1;i<31;++i)s[i]=std::uint64_t(16807)*s[i-1]%2147483647;for(int i=0;i<310;++i)next();}
  std::uint32_t next(){s[front]+=s[rear];std::uint32_t x=s[front]>>1;front=(front+1)%31;rear=(rear+1)%31;return x;}
};
static void compare_math(const float* x,const float* actual,const float* cpu,int cols,bool categorical){
  std::vector<long double> weights(cols);
  long double maximum=x[0],sum=0,mass=0;
  for(int j=0;j<cols;++j){need(std::isfinite(x[j]),"finite input");if(x[j]>maximum)maximum=x[j];}
  if(categorical){
    // Independently aggregate a13-category partition function, unlike source
    // left-fold784 FP32 exponentials. This shortcut is TEST ONLY.
    std::uint64_t count[13]={};long double category[13];
    for(int j=0;j<cols;++j){
      bool valid=std::isfinite(x[j])&&x[j]>=0&&x[j]<=12&&std::trunc(x[j])==x[j];
      need(valid,"native categorical source range");if(!valid)return;
      ++count[int(x[j])];
    }
    for(int k=0;k<13;++k){category[k]=std::exp((long double)k-maximum);sum+=count[k]*category[k];}
    for(int j=0;j<cols;++j)weights[j]=category[int(x[j])];
  }else{
    for(int j=0;j<cols;++j){weights[j]=std::exp((long double)x[j]-maximum);sum+=weights[j];}
  }
  for(int j=0;j<cols;++j){
    long double ideal=weights[j]/sum,error=std::fabs((long double)actual[j]-ideal);
    max_abs=std::max(max_abs,error);
    need(std::isfinite(actual[j])&&actual[j]>=0&&actual[j]<=1,"finite probability range");
    need(error<=1e-3L,"independent ideal original absolute1e-3 tolerance");
    need(bits(actual[j],cpu[j]),"source CPU FP32 every output bit");
    if(j&&x[j]==x[j-1])need(bits(actual[j],actual[j-1]),"equal logits same probability");
    mass+=actual[j];
  }
  max_mass=std::max(max_mass,std::fabs(mass-1));
  need(std::fabs(mass-1)<=1e-3L,"probability mass fixed runbook bound");++rows_checked;
}
static void fixtures(){
  int cases=0;
  for(int rows:{1,2,17})for(int cols:{1,2,3,7,31,257,784,1025,8193})for(int pattern=0;pattern<6;++pattern){
    std::vector<float>x(rows*cols),out(rows*cols+2,-9),cpu(rows*cols),alias,shifted(rows*cols),sy(rows*cols);
    for(int r=0;r<rows;++r)for(int j=0;j<cols;++j){
      float v=0;
      if(pattern==0)v=float(r)-2;
      if(pattern==1)v=float((j*17+r*3)%65-32)*.0625f;
      if(pattern==2)v=j%2?FLT_MAX:-FLT_MAX;
      if(pattern==3)v=float(j%201-100)*10;
      if(pattern==4)v=j==(r+1)%cols?12.f:0.f;
      if(pattern==5)v=float((j*7+r)%13);
      x[r*cols+j]=v;shifted[r*cols+j]=v+32.f;
    }
    alias=x;softMax(rows,cols,x.data(),out.data()+1);softMax_cpu(rows,cols,x.data(),cpu.data());
    need(out.front()==-9&&out.back()==-9,"output canaries");
    for(int r=0;r<rows;++r)compare_math(x.data()+r*cols,out.data()+1+r*cols,cpu.data()+r*cols,cols,false);
    softMax(rows,cols,alias.data(),alias.data());
    need(std::memcmp(alias.data(),out.data()+1,alias.size()*4)==0,"source-safe exact in-place rows");
    if(pattern==0||pattern==1||pattern==4||pattern==5){
      softMax(rows,cols,shifted.data(),sy.data());
      need(std::memcmp(sy.data(),out.data()+1,sy.size()*4)==0,"exact representable constant shift invariance");
    }
    ++cases;
  }
  float x[3]={0.f,std::log(2.f),std::log(4.f)},y[3];softMax(1,3,x,y);
  for(int j=0;j<3;++j)need(std::fabs((long double)y[j]-(1<<j)/7.L)<1e-6L,"known weights1:2:4");
  float guard=-9;softMax(0,7,&guard,&guard);need(guard==-9,"zero-row API no writes");
  Rng rng;std::srand(2);for(int i=0;i<1000000;++i)need(rng.next()==(unsigned)std::rand(),"independent seed2glibc rawdraws");
  std::printf("fixtures cases=%d\n",cases);
}
static void read(FILE* f,void* p,std::size_t bytes){if(std::fread(p,1,bytes,f)!=bytes){std::fprintf(stderr,"Truncated softmax capture\n");std::exit(2);}}
static int actual(const char* path,int rows,int cols,int repeat){
  if(rows<=0||cols<=0||repeat<=0||std::uint64_t(rows)*cols>2147483647ULL)return 2;
  FILE* f=std::fopen(path,"rb");if(!f){std::perror(path);return 2;}
  std::uint32_t h[6],want[6]={0x534d4231,1,(unsigned)rows,(unsigned)cols,(unsigned)repeat,4};
  read(f,h,sizeof h);need(std::memcmp(h,want,sizeof h)==0,"exact native shape/repeat/float schema");if(failures){std::fclose(f);return 2;}
  std::size_t n=std::size_t(rows)*cols;
  std::vector<float> input(n),output(n),reference(n),source(cols);
  read(f,input.data(),n*4);read(f,output.data(),n*4);read(f,reference.data(),n*4);
  need(std::fgetc(f)==EOF&&!std::ferror(f),"exact captured3fullfields/no trailing");need(std::fclose(f)==0,"capture close");
  Rng rng;
  for(std::size_t j=0;j<n;++j){float expected=rng.next()%13;need(bits(input[j],expected),"ALLactual inputRNG/source integer casts");}
  for(int r=0;r<rows;++r){
    const float* x=input.data()+std::size_t(r)*cols;const float* y=output.data()+std::size_t(r)*cols;
    softMax_cpu(1,cols,x,source.data());
    for(int j=0;j<cols;++j)need(bits(reference[std::size_t(r)*cols+j],source[j]),"ALLactual native CPU-reference bits");
    compare_math(x,y,source.data(),cols,true);
  }
  std::printf("actual full fields=%llu perarray3/RNGdraws=%llu rows=%d cols=%d repeats=%d\n",(unsigned long long)n,(unsigned long long)n,rows,cols,repeat);
  return 0;
}
int main(int argc,char** argv){
  if(argc==1)fixtures();
  else if(argc==6&&std::strcmp(argv[1],"--check")==0){if(actual(argv[2],std::atoi(argv[3]),std::atoi(argv[4]),std::atoi(argv[5])))return 2;}
  else return 2;
  std::printf("%s checks=%llu rows=%llu failures=%llu maxabs=%.12Lg maxmass=%.12Lg\n",failures?"FAIL":"PASS",checks,rows_checked,failures,max_abs,max_mass);
  return failures?1:0;
}
