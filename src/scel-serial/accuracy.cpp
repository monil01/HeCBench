// Test-only independent stable log-sum-exp, gradients, RNG integer bitmath.
#include "kernel.h"
#include "functions.h"
#include "reference.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

static uint64_t checks=0;
static long double max_term_error=0,max_output_error=0,max_gradient_error=0;
static void require(bool ok,const char* why) {++checks;if(!ok) throw std::runtime_error(why);}
static void exact(float a,float b) {
  require(std::isfinite(a)&&std::memcmp(&a,&b,4)==0,"FP32 source/RNG bit mismatch");
}
static void close(float actual,long double expected,long double& max_error) {
  long double error=fabsl((long double)actual-expected);max_error=std::max(max_error,error);
  require(std::isfinite(actual)&&std::isfinite(expected)&&error<=1e-3L,
          "independent math exceeds unchanged absolute1e-3");
}
static long double softplus(long double x) {return std::max(0.L,x)+log1pl(expl(-fabsl(x)));}
static long double loss(int mode,long double x,long double y) {
  if(mode==0) return softplus(x)-x*y;
  if(mode==1) return (2*y-1)*softplus(-x);
  return (1-y)*softplus(x)-x*y;
}
static float production_term(int mode,float x,float y) {
  if(mode==0) return sigmoid_xent_forward(x,y);
  if(mode==1) return sigmoid_xent_forward_with_log_d_trick(x,y);
  return unjoined_sigmoid_xent_forward(x,y);
}
static float source_term(int mode,float x,float y) {
  if(mode==0) return source_cpu::sigmoid_xent_forward(x,y);
  if(mode==1) return source_cpu::sigmoid_xent_forward_with_log_d_trick(x,y);
  return source_cpu::unjoined_sigmoid_xent_forward(x,y);
}
// Actual libstdc++ host default engine is minstd_rand0. This separate integer
// Park-Miller recurrence and polar transform verifies every generated input.
// Production remains the unmodified standard engine/distribution initializer.
struct InputBits {
  uint64_t state=123; bool saved=false;float spare=0;
  uint32_t raw() {state=state*16807u%2147483647u;return uint32_t(state);}
  float unit() {
    float u=float(raw()-1u)/float(2147483646u);
    return u<1.f?u:std::nextafter(1.f,0.f);
  }
  float normal() {
    if(saved) {saved=false;return spare*1.f+0.f;}
    float x,y,r;
    do {x=2.f*unit()-1.f;y=2.f*unit()-1.f;r=x*x+y*y;} while(r>1.f||r==0.f);
    float multiplier=std::sqrt(-2.f*std::log(r)/r);
    spare=x*multiplier;saved=true;return (y*multiplier)*1.f+0.f;
  }
};
static void rng_fixture() {
  InputBits known;known.state=1;
  for(uint32_t value:{16807u,282475249u,1622650073u,984943658u,1144108930u})
    require(known.raw()==value,"known Park-Miller integer fixture");
  require(std::default_random_engine::min()==1 && std::default_random_engine::max()==2147483646,
          "host default engine differs: independent RNG control must be reviewed");
  InputBits bits;std::default_random_engine rng(123);std::normal_distribution<float> normal(0.f,1.f);
  for(int i=0;i<100000;++i) exact(bits.normal(),normal(rng));
}
static void fixtures() {
  rng_fixture();
  for(float x:{-1000.f,-100.f,-16.f,-4.f,-1.f,-0.f,0.f,.25f,1.f,4.f,16.f,100.f,1000.f})
    for(float y:{-3.f,0.f,.25f,1.f,4.f}) for(int m=0;m<3;++m) {
      float term=production_term(m,x,y);exact(term,source_term(m,x,y));
      close(-term,loss(m,x,y),max_term_error);
      if(m==0&&(y==0||y==1)) require(-term>=0,"binary BCE nonnegative");
      if(m==2&&y==1) close(-term,-(long double)x,max_term_error);
    }
  for(float x:{-4.f,-1.f,0.f,1.f,4.f}) for(float y:{0.f,.25f,1.f}) for(int m=0;m<3;++m) {
    float h=.025f;
    float derivative=(-production_term(m,x+h,y)+production_term(m,x-h,y))/(2*h);
    long double sigmoid=1/(1+expl(-(long double)x));
    long double gradient=m==0?sigmoid-y:m==1?(2*y-1)*(sigmoid-1):(1-y)*sigmoid-y;
    close(derivative,gradient,max_gradient_error);
    if(m==0) close(-production_term(m,x,1),-production_term(m,-x,0),max_term_error);
    if(m==1) close(-production_term(m,x,1),-production_term(0,x,1),max_term_error);
  }
  for(int inner:{1,2,3,17,255,256,257,50176}) {
    int outer=3;size_t n=size_t(outer+1)*inner;
    std::vector<float> x(n),y(n),out(outer+1),source(outer);
    for(size_t i=0;i<size_t(outer)*inner;++i) {
      x[i]=float(int(i%37)-18)/8.f;y[i]=float(int(i%11)-4)/4.f;
    }
    // Source allocates/initializes an extra row but kernel must NEVER read it.
    for(size_t i=size_t(outer)*inner;i<n;++i) x[i]=y[i]=std::numeric_limits<float>::quiet_NaN();
    for(int mode=0;mode<3;++mode) {
      out[outer]=12345;
      SigmoidCrossEntropyWithLogitsKernel(outer,inner,mode==1,mode==2,x.data(),y.data(),out.data());
      source_cpu::reference(outer,inner,mode==1,mode==2,x.data(),y.data(),source.data());
      require(out[outer]==12345,"kernel writes beyond outer outputs");
      for(int row=0;row<outer;++row) {
        exact(out[row],source[row]);long double sum=0;
        for(int col=0;col<inner;++col) sum+=loss(mode,x[size_t(row)*inner+col],y[size_t(row)*inner+col]);
        close(out[row],sum/inner,max_output_error);
      }
    }
    // Unjoined takes precedence even if both flags set, as literal source does.
    SigmoidCrossEntropyWithLogitsKernel(outer,inner,true,true,x.data(),y.data(),out.data());
    source_cpu::reference(outer,inner,true,true,x.data(),y.data(),source.data());
    for(int row=0;row<outer;++row) exact(out[row],source[row]);
  }
  for(int m=0;m<3;++m) {
    float x[3]={0,0,0},y[3]={0,.25f,1},out[1];
    SigmoidCrossEntropyWithLogitsKernel(1,3,m==1,m==2,x,y,out);
    long double expected=m==0?logl(2.L):m==1?-logl(2.L)/6:7*logl(2.L)/12;
    close(out[0],expected,max_output_error);
  }
}
static void read(FILE* f,void* p,size_t n) {require(std::fread(p,1,n,f)==n,"truncated actual evidence");}
static void actual(const char* path) {
  FILE* f=std::fopen(path,"rb");require(f!=nullptr,"cannot open actual evidence");
  uint32_t h[5];read(f,h,sizeof(h));
  require(h[0]==0x5343454cu&&h[4]==3&&h[1]>0&&h[2]>0&&h[3]>0&&
          (uint64_t(h[1])+1)*h[2]<=uint64_t(INT_MAX)/4,"invalid actual dimensions/header");
  int outer=int(h[1]),inner=int(h[2]);size_t n=(size_t(outer)+1)*inner;
  std::vector<float> x(n),y(n),out(outer),source(outer);
  read(f,x.data(),n*4);read(f,y.data(),n*4);
  InputBits bits;
  for(size_t i=0;i<n;++i) {exact(x[i],bits.normal());exact(y[i],bits.normal()+1.f);}
  std::printf("Every input RNG bit checked: %zu floats incl unused extra row; repeat=%u\n",2*n,h[3]);std::fflush(stdout);
  for(int mode=0;mode<3;++mode) {
    uint32_t flags[2];read(f,flags,sizeof(flags));
    require(flags[0]==uint32_t(mode==1)&&flags[1]==uint32_t(mode==2),"mode order/flags");
    read(f,out.data(),size_t(outer)*4);
    source_cpu::reference(outer,inner,mode==1,mode==2,x.data(),y.data(),source.data());
    for(int row=0;row<outer;++row) {
      exact(out[row],source[row]);long double sum=0;
      for(int col=0;col<inner;++col) {
        size_t i=size_t(row)*inner+col;
        float term=production_term(mode,x[i],y[i]);exact(term,source_term(mode,x[i],y[i]));
        long double expected=loss(mode,x[i],y[i]);
        close(-term,expected,max_term_error);sum+=expected;
      }
      close(out[row],sum/inner,max_output_error);
    }
    std::printf("PASS full mode%d: every %zu actual contributing term and %d outputs\n",mode,size_t(outer)*inner,outer);std::fflush(stdout);
  }
  require(std::fgetc(f)==EOF,"extra actual evidence bytes");require(std::fclose(f)==0,"actual close failed");
}
int main(int argc,char** argv) try {
  if(argc==1) fixtures();else if(argc==2) actual(argv[1]);
  else throw std::runtime_error("usage: accuracy [complete_actual.bin]");
  std::printf("PASS checks=%llu max_term_abs=%.12Lg max_output_abs=%.12Lg max_gradient_abs=%.12Lg\n",
    (unsigned long long)checks,max_term_error,max_output_error,max_gradient_error);return 0;
} catch(const std::exception& e) {std::fprintf(stderr,"accuracy FAIL: %s\n",e.what());return 2;}
