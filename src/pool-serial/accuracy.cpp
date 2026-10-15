#include "pool.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <climits>
#include <vector>
static unsigned long long checks=0;
static long double max_error=0;
static void need(bool ok,const char *why){++checks;if(!ok){std::fprintf(stderr,"FAIL %s checks=%llu\n",why,checks);std::exit(2);}}
static uint32_t bits(float x){uint32_t u;std::memcpy(&u,&x,4);return u;}
struct Rng {uint32_t state[31];int front=3,rear=0;explicit Rng(uint32_t seed){state[0]=seed;for(int i=1;i<31;i++)state[i]=16807ull*state[i-1]%2147483647;for(int i=0;i<310;i++)next();}uint32_t next(){uint32_t v=state[front]+state[rear];state[front]=v;if(++front==31)front=0;if(++rear==31)rear=0;return v>>1;}};
// Independent integer IEEE754 encoder for rand()/float(RAND_MAX).
// RAND_MAX=2^31-1 rounds to2^31; division is then exact power-of-two scaling.
static uint32_t fraction_bits(uint32_t x){
  if(!x)return 0;
  unsigned e=0;for(uint32_t t=x;t>>1;t>>=1)++e;
  uint32_t m;
  if(e<=23)m=x<<(23-e);
  else{unsigned sh=e-23;m=x>>sh;uint32_t r=x&((1u<<sh)-1),half=1u<<(sh-1);if(r>half||(r==half&&(m&1)))++m;if(m==16777216){m>>=1;++e;}}
  return ((e+127-31)<<23)|(m&0x7fffff);
}
static size_t pos(const Shape &s,int n,int c,int y,int x,bool nhwc,bool output=false){int h=output?s.oh:s.ih,w=output?s.ow:s.iw;return nhwc?((size_t(n)*h+y)*w+x)*s.channels+c:((size_t(n)*s.channels+c)*h+y)*w+x;}
// Independent transposed window-incidence scatter, not the production gather.
static std::vector<long double> transpose(const Shape &s,const float *dy,bool nhwc,bool exclusive,bool one_plane=false){
  std::vector<long double> result(one_plane?size_t(s.ih)*s.iw:input_count(s),0);
  int nb=one_plane?1:s.batch,nc=one_plane?1:s.channels;
  for(int n=0;n<nb;n++)for(int c=0;c<nc;c++)for(int py=0;py<s.oh;py++)for(int px=0;px<s.ow;px++){
    int64_t lowy=int64_t(py)*4-1,lowx=int64_t(px)*4-1;
    int64_t y0=std::max<int64_t>(0,lowy),x0=std::max<int64_t>(0,lowx),y1=std::min<int64_t>(s.ih,lowy+11),x1=std::min<int64_t>(s.iw,lowx+11);
    if(y0>=y1||x0>=x1)continue;
    long double value=static_cast<long double>(dy[pos(s,n,c,py,px,nhwc,true)])/(exclusive?(y1-y0)*(x1-x0):121);
    for(int64_t y=y0;y<y1;y++)for(int64_t x=x0;x<x1;x++)result[one_plane?size_t(y)*s.iw+x:pos(s,n,c,int(y),int(x),nhwc)]+=value;
  }
  return result;
}
static void read(FILE *f,void *p,size_t n){need(std::fread(p,1,n,f)==n,"capture complete");}
static void artifact(const char *path,bool standard){
  FILE *f=std::fopen(path,"rb");need(f!=nullptr,"open actualcapture");uint64_t magic;Shape s;
  read(f,&magic,8);read(f,&s,28);need(magic==0x504f4f4c47524131ULL,"magic/version");
  int64_t ni=1,no=1;need(s.batch>0&&s.channels>0&&s.ih>0&&s.iw>0&&s.oh>0&&s.ow>0&&s.repeat>0,"positive shape");
  for(int v:{s.batch,s.channels,s.ih,s.iw}){need(ni<=INT_MAX/v,"source input range");ni*=v;}
  for(int v:{s.batch,s.channels,s.oh,s.ow}){need(no<=INT_MAX/v,"source output range");no*=v;}
  if(standard)need(s.batch==128&&s.channels==48&&s.ih==224&&s.iw==224&&s.oh==54&&s.ow==54&&s.repeat==100,"FULL original standard contract");
  std::vector<float> input(ni),output(no),dy(no),dx(ni),gold(ni),cpu(ni);
  read(f,input.data(),ni*4);read(f,output.data(),no*4);read(f,dy.data(),no*4);read(f,dx.data(),ni*4);read(f,gold.data(),ni*4);
  need(std::fgetc(f)==EOF&&!std::ferror(f),"no trailing capture");need(!std::fclose(f),"capture close");
  Rng rng(123);need(RAND_MAX==2147483647,"source random platform");
  for(int64_t i=0;i<ni;i++)need(bits(input[i])==fraction_bits(rng.next()),"ALLactual unusedinput source RNG bits");
  float derivative=s.iw*s.ih;
  for(int64_t i=0;i<no;i++){need(bits(output[i])==fraction_bits(rng.next()),"ALLactual unusedoutput source RNG bits");need(bits(dy[i])==bits(derivative),"ALLactual outputgrad source constant");}
  pool_source(input.data(),output.data(),dy.data(),cpu.data(),s);
  // Every actual dy has been checked constant; identical spatial incidence
  // across all NCHW batch/channel planes permits ONE independently computed
  // mathematical plane. Every actual output in every plane is still checked.
  auto real=transpose(s,dy.data(),false,true,true);
  for(int64_t i=0;i<ni;i++){
    need(bits(gold[i])==bits(cpu[i])&&bits(dx[i])==bits(cpu[i]),"ALLactual gold+production literalCPU bits");
    long double expected=real[size_t(i)%(size_t(s.ih)*s.iw)],err=std::fabs(static_cast<long double>(dx[i])-expected);
    max_error=std::max(max_error,err);
    need(std::isfinite(dx[i])&&err<=1e-3L,"ALLactual independent incidence-transpose math originalabs1e-3");
  }
  std::printf("PASS wholeactual5arrays/RNG/sourceCPU/independenttranspose input=%lld output=%lld checks=%llu max_math_abs=%.15Lg\n",(long long)ni,(long long)no,checks,max_error);
}
static void fixtures(){
  Rng rng(123);std::srand(123);for(int i=0;i<100000;i++){uint32_t raw=rng.next();need(raw==unsigned(std::rand()),"independent RNG stream");need(fraction_bits(raw)==bits(float(raw)/float(RAND_MAX)),"integer-only IEEE RNG normalization");}
  for(int w:{1,2,7,11,12,17,32,33})for(int h:{1,3,10,17})for(bool nhwc:{false,true})for(bool exclusive:{false,true}){
    Shape s{2,3,h,w,3,4,3};int ni=input_count(s),no=output_count(s);
    std::vector<float> input(ni),output(no),dy(no),dx(ni+2),gold(ni);
    for(int i=0;i<ni;i++)input[i]=float(i%13)-5;
    for(int i=0;i<no;i++){output[i]=float(i%7);dy[i]=float(i%17)-8;}
    dx.front()=dx.back()=-999;
    auto real=transpose(s,dy.data(),nhwc,exclusive);
    for(int rep=0;rep<3;rep++){
      pool_kernel(input.data(),output.data(),dy.data(),dx.data()+1,s,nhwc,exclusive);pool_source(input.data(),output.data(),dy.data(),gold.data(),s,nhwc,exclusive);
      need(dx.front()==-999&&dx.back()==-999,"gradient boundaries");
      for(int i=0;i<ni;i++){need(bits(dx[i+1])==bits(gold[i]),"ALLfixture source bits");need(std::fabs(static_cast<long double>(dx[i+1])-real[i])<=1e-3L,"independent variable-gradient transpose");}
    }
    // Avg derivative must not depend on input/output values.
    std::fill(input.begin(),input.end(),0);std::fill(output.begin(),output.end(),999);
    pool_kernel(input.data(),output.data(),dy.data(),dx.data()+1,s,nhwc,exclusive);
    need(!std::memcmp(dx.data()+1,gold.data(),size_t(ni)*4),"Avg derivative independent of data values");
  }
  Shape s{1,1,224,224,54,54,1};std::vector<float> in(input_count(s),0),out(output_count(s),0),dy(output_count(s),50176),dx(input_count(s));
  pool_kernel(in.data(),out.data(),dy.data(),dx.data(),s);auto real=transpose(s,dy.data(),false,true);
  for(size_t i=0;i<dx.size();i++){long double e=std::fabs(static_cast<long double>(dx[i])-real[i]);max_error=std::max(max_error,e);need(e<=1e-3L,"FULL original spatial math before native");}
  Shape known{1,1,4,4,1,1,1};float x[16]={},y[1]={},g[1]={1},actual[16];
  pool_kernel(x,y,g,actual,known);long double mass=0;
  for(float value:actual){need(value==0.0625f,"known clipped16point average derivative");mass+=value;}
  need(mass==1,"gradient conservation per valid exclusive window");
  std::printf("PASS source+independent transpose/layout/exclusive/boundary/RNG fixtures checks=%llu max_original_math_abs=%.15Lg\n",checks,max_error);
}
int main(int argc,char **argv){if(argc==1){fixtures();return 0;}if(argc==2){artifact(argv[1],false);return 0;}if(argc==3&&!std::strcmp(argv[1],"--standard")){artifact(argv[2],true);return 0;}return 2;}
