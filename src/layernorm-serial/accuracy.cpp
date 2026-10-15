// Independent test-only integer RNG, population statistics and affine math.
#include "common.h"
#include "kernel.h"
#include "reference.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
static uint64_t checks=0;
static void require(bool b,const char*s){++checks;if(!b)throw std::runtime_error(s);}
static bool bits(float a,float b){return !std::memcmp(&a,&b,4);}
static void near(long double a,long double b,const char*s){require(std::isfinite(a)&&std::isfinite(b)&&fabsl(a-b)<=1e-5L+fabsl(b)*FLT_EPSILON,s);}
struct RandMath {
  uint32_t w[31];int f=3,r=0;uint64_t draws=0;
  RandMath(){int64_t x=1;w[0]=1;for(int i=1;i<31;++i){x=(x*16807)%2147483647;w[i]=x;}for(int i=0;i<310;++i)next();draws=0;}
  uint32_t next(){w[f]+=w[r];uint32_t v=w[f]>>1;f=(f+1)%31;r=(r+1)%31;++draws;return v;}
  float value(){float word=float(next());float canonical=std::ldexp(word,-31);return canonical*2.f-1.f;}
};
static void exact(const std::vector<float>&a,const std::vector<float>&b,const char*s){require(a.size()==b.size(),"array length");for(size_t i=0;i<a.size();++i)require(bits(a[i],b[i]),s);}
static void math(const std::vector<float>&x,const std::vector<float>&w,const std::vector<float>&b,
 const std::vector<float>&out,const std::vector<float>&m,const std::vector<float>&s,int rows,int C){
  long double maxout=0,maxmean=0,maxstd=0;
  for(int row=0;row<rows;++row){
    // Centered moments in long double, not the FP32 production/reference.
    long double center=0;for(int c=0;c<C;++c)center+=(long double)x[size_t(row)*C+c];center/=C;
    long double variance=0;for(int c=0;c<C;++c){long double d=(long double)x[size_t(row)*C+c]-center;variance+=d*d;}variance/=C;
    long double inv=1/sqrtl(variance+(long double)1e-5f);
    near(m[row],center,"independent mean");near(s[row],inv,"independent population variance/rstd");
    maxmean=std::max(maxmean,fabsl(m[row]-center));maxstd=std::max(maxstd,fabsl(s[row]-inv));
    for(int c=0;c<C;++c){long double expected=((long double)x[size_t(row)*C+c]-center)*inv*w[c]+b[c];
      near(out[size_t(row)*C+c],expected,"independent normalized affine output");maxout=std::max(maxout,fabsl(out[size_t(row)*C+c]-expected));}
  }
  std::printf("independent mean/population-variance/rstd/affine rows=%d C=%d fields=%zu max_errors(out,mean,rstd)=(%.10Lg,%.10Lg,%.10Lg) PASS\n",rows,C,out.size()+m.size()+s.size(),maxout,maxmean,maxstd);
}
static void fixtures(){
  RandMath integer;srand(0);require(integer.next()==1804289383U,"known seed0==seed1 first libc word");
  RandMath model;
  for(int i=0;i<10000;++i){int word=rand();require(uint32_t(word)==model.next(),"independent glibc recurrence");}
  RandMath values;srand(0);std::vector<float> actual(10000);make_random_float(actual.data(),actual.size());
  for(float v:actual)require(bits(v,values.value()),"independent source float RNG rounding/map");
  for(int C:{1,2,3,7,31,32,33,63,64,65,127,129,257,768,12288}){
    int B=1,T=3;std::vector<float>x(B*T*C),w(C),b(C),out(x.size()),ref(x.size()),m(B*T),s(B*T),rm(B*T),rs(B*T);
    for(int c=0;c<C;++c){w[c]=float(c%5-2)*.25f;b[c]=float(c%7-3)*.125f;}
    for(int row=0;row<B*T;++row)for(int c=0;c<C;++c)x[row*C+c]=row==0?2.f:(row==1?float(c%2)*2.f-1.f:float(c%4)-1.5f);
    layernorm_forward_cpu(ref.data(),rm.data(),rs.data(),x.data(),w.data(),b.data(),B,T,C);
    for(int block:{32,64,128,256,512,1024}){
      for(int repeat=0;repeat<3;++repeat)layernorm_forward_kernel(out.data(),m.data(),s.data(),x.data(),w.data(),b.data(),B,T,C,block);
      exact(out,ref,"source all fixture outputs");exact(m,rm,"source fixture means");exact(s,rs,"source fixture rstd");
      math(x,w,b,out,m,s,B*T,C);
      for(int c=0;c<C;++c)require(bits(out[c],b[c]),"constant-row epsilon/affine result");
    }
  }
  // Known zero-mean symmetric line, exact shift and negative scale. Epsilon
  // breaks naive scale invariance; test the correct epsilon-aware identity.
  std::vector<float>x{-3,-1,1,3},y(4),w(4,1),b(4,0),o(4),p(4),m(1),s(1),ym(1),ys(1);
  for(int i=0;i<4;++i)y[i]=-2*x[i]+16;
  layernorm_forward_kernel(o.data(),m.data(),s.data(),x.data(),w.data(),b.data(),1,1,4,32);
  layernorm_forward_kernel(p.data(),ym.data(),ys.data(),y.data(),w.data(),b.data(),1,1,4,1024);
  near(m[0],0,"known symmetric mean");near(ym[0],16,"shifted mean");
  for(int i=0;i<4;++i)near(p[i],-2.L*sqrtl(5.L+1e-5f)/sqrtl(20.L+1e-5f)*o[i],"epsilon-aware shift/scale relation");
  float nan=std::numeric_limits<float>::quiet_NaN();bool caught=false;
  try{validate_result(&nan,&nan,"nonfinite",1,1e-5f);}catch(const std::runtime_error&){caught=true;}require(caught,"explicit nonfinite source validation fails");
}
static void read(std::ifstream&in,void*p,size_t bytes){in.read(static_cast<char*>(p),bytes);require(bool(in),"capture length/read");}
static void verify(const char*path){
  std::ifstream in(path,std::ios::binary);require(bool(in),"capture exists");uint64_t h[8];read(in,h,sizeof(h));
  require(h[0]==0x4c415945524eULL&&h[1]==1&&h[5]==0&&h[6]==32&&h[7]==6,"canonical OMP capture header");
  require(h[2]>0&&h[3]>0&&h[4]>0&&h[2]*h[3]*h[4]<=2147483647,"safe shape");
  int B=h[2],T=h[3],C=h[4],rows=B*T;size_t N=size_t(rows)*C;
  std::vector<float>x(N),w(C),b(C),ref(N),m(rows),s(rows),out(N),dm(rows),ds(rows);
  read(in,x.data(),N*4);read(in,w.data(),C*4);read(in,b.data(),C*4);read(in,ref.data(),N*4);read(in,m.data(),rows*4);read(in,s.data(),rows*4);
  read(in,out.data(),N*4);read(in,dm.data(),rows*4);read(in,ds.data(),rows*4);char extra;require(!in.read(&extra,1),"capture exactEOF");
  RandMath rng;for(float v:x)require(bits(v,rng.value()),"all actual input source RNG");for(float v:w)require(bits(v,rng.value()),"actual weights RNG");for(float v:b)require(bits(v,rng.value()),"actual biases RNG");
  std::printf("all independent RNG draws=%llu PASS\n",(unsigned long long)rng.draws);
  exact(out,ref,"all actual outputs exact original CPU");exact(dm,m,"all actual means exact sourceCPU");exact(ds,s,"all actual rstd exact sourceCPU");
  std::vector<float> cpu(N),cm(rows),cs(rows);layernorm_forward_cpu(cpu.data(),cm.data(),cs.data(),x.data(),w.data(),b.data(),B,T,C);
  exact(cpu,ref,"actual sourceCPU replay all output fields");exact(cm,m,"actual sourceCPU replay means");exact(cs,s,"actual sourceCPU replay rstd");
  math(x,w,b,out,dm,ds,rows,C);
  std::printf("all actual inputs/weights/bias/sourceCPU/output/mean/rstd capture verified PASS\n");
}
int main(int argc,char**argv)try{
  if(argc==1||(argc==2&&std::string(argv[1])=="--fixtures"))fixtures();
  else if(argc==3&&std::string(argv[1])=="--state")verify(argv[2]);
  else throw std::invalid_argument("accuracy [--fixtures|--state file]");
  std::printf("checks=%llu PASS\n",(unsigned long long)checks);return 0;
}catch(const std::exception&e){std::fprintf(stderr,"accuracy FAIL: %s checks=%llu\n",e.what(),(unsigned long long)checks);return 1;}
