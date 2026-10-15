// Test-only literal source control and independent balanced-tree/prefix math.
#include "kernel.h"
#include "source_cpu.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
static unsigned long long checks=0,failures=0,cases=0;
static void need(bool ok,const char* what){++checks;if(!ok&&failures++<8)std::fprintf(stderr,"FAIL %s at%llu\n",what,checks);}
static int(*kernels[])(const int*,int)={reduction1,reduction2,reduction4,reduction8,reduction16};
static int(*sources[])(const int*,int)={source1,source2,source4,source8,source16};
struct RandomBits{
  std::uint32_t state[31];int front=3,rear=0;
  RandomBits(){state[0]=1;for(int i=1;i<31;++i)state[i]=std::uint64_t(state[i-1])*16807%2147483647;for(int i=0;i<310;++i)next();}
  std::uint32_t next(){state[front]+=state[rear];auto x=state[front]>>1;front=(front+1)%31;rear=(rear+1)%31;return x;}
};
static std::int64_t tree(const int* p,int n){
  std::vector<std::int64_t> v(p,p+n);
  while(v.size()>1){std::size_t m=(v.size()+1)/2;for(std::size_t j=0;j<m;++j)v[j]=v[2*j]+(2*j+1<v.size()?v[2*j+1]:0);v.resize(m);}
  return v.empty()?0:v[0];
}
static void fixtures(){
  RandomBits random;std::srand(1);for(int i=0;i<100000;++i)need(random.next()==unsigned(std::rand()),"independentglibcdefaultseed1");
  std::uint32_t bits=1234567;
  for(int n=0;n<=257;++n)for(int pattern=0;pattern<7;++pattern){
    ++cases;std::vector<int> v(n+2,0x12345678),before;
    for(int i=0;i<n;++i){int value=0;if(pattern==1)value=1;if(pattern==2)value=i%2;if(pattern==3)value=i%9-4;if(pattern==4)value=i==n-1?17:0;if(pattern==5)value=i==0?-19:0;if(pattern==6){bits^=bits<<13;bits^=bits>>17;bits^=bits<<5;value=bits%2;}v[i+1]=value;}
    before=v;
    for(int method=0;method<5;++method){int factor=1<<method,consumed=n/factor*factor;
      std::int64_t ideal=tree(v.data()+1,consumed);int source=sources[method](v.data()+1,n);
      for(int repeat=0;repeat<3;++repeat){int actual=kernels[method](v.data()+1,n);need(actual==source,"ALLoriginalsourceunrolledloopresults");need(actual==ideal,"independentwidebalancedtree/floorprefixmath");}
      need(v==before,"ALLinputbytes/canariesunchanged");
    }
  }
  int last[17]={};last[16]=1;need(reduction1(last,17)==1&&reduction16(last,17)==0,"sourcefloor-taildrop NOTsilenttailfix");
  std::printf("fixtures cases=%llu/all5unrolls/exhaustiveboundarylengths257/patterns/floortails/3physicalrepeats/RNG\n",cases);
}
static void read(FILE* f,void* p,std::size_t n){if(std::fread(p,1,n,f)!=n){std::fprintf(stderr,"Truncated reduction capture\n");std::exit(2);}}
static void actual(const char* path,int size,int repeat){
  if(size<=0||repeat<=0)std::exit(2);
  FILE* f=std::fopen(path,"rb");if(!f)std::exit(2);
  std::uint32_t h[5],want[5]={0x41524431,1,(unsigned)size,(unsigned)repeat,21};read(f,h,sizeof h);need(!std::memcmp(h,want,sizeof h),"exactinputlength/repeat/21resultsheader");if(failures){std::fclose(f);return;}
  std::vector<int> input(size);read(f,input.data(),std::size_t(size)*4);int checksum,result[21];read(f,&checksum,4);read(f,result,sizeof result);need(std::fgetc(f)==EOF&&!std::ferror(f),"exactcapturelength");need(std::fclose(f)==0,"captureclose");
  RandomBits random;std::uint64_t ones[5]={};
  for(int i=0;i<size;++i){int value=input[i];need(value==int(random.next()%2),"ALLactualsourceRNGinputbits");need(value==0||value==1,"ALLbinarydomain");for(int method=0;method<5;++method)if(i<size/(1<<method)*(1<<method))ones[method]+=value==1;}
  need(checksum==std::int64_t(ones[0]),"actualsourceCPUchecksum vs independentbinarycardinality");
  int control[5];for(int method=0;method<5;++method)control[method]=sources[method](input.data(),size);
  for(int stage=0;stage<21;++stage){int method=stage==0?0:(stage-1)%5;need(result[stage]==control[method],"ALLactualwarm-and20finals exactliteralCPUloop");need(result[stage]==std::int64_t(ones[method]),"ALLactualwarm-and20finals independentprefixcardinality");}
  std::printf("ALLactualinput=%d pluschecksum+21results/sourceCPUfiveonce/independentRNG-prefixmath; repeat=%d\n",size,repeat);
}
int main(int argc,char** argv){
  if(argc==1)fixtures();
  else if(argc==5&&!std::strcmp(argv[1],"--check"))actual(argv[2],std::atoi(argv[3]),std::atoi(argv[4]));
  else if(argc==2&&!std::strcmp(argv[1],"--bad-geometry")){reduction1(nullptr,1);return 2;}
  else return 2;
  std::printf("%s checks=%llu failures=%llu\n",failures?"FAIL":"PASS",checks,failures);return failures?1:0;
}
