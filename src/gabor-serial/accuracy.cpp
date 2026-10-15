// Test only: matrix-form Gaussian/plane-wave math, analytic Fourier fixtures.
#include "kernel.h"
#include "reference.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>
static uint64_t checks=0;
static long double max_error=0;
static void require(bool ok,const char* message) {++checks;if(!ok) throw std::runtime_error(message);}
static void exact(double a,double b) {
  require(std::isfinite(a)&&std::memcmp(&a,&b,8)==0,"actual/source FP64 bit mismatch");
}
static void close(double actual,long double expected) {
  long double error=fabsl((long double)actual-expected);max_error=std::max(max_error,error);
  // Source native threshold remains1e-3. This additional oracle is tighter,
  // making validation meaningful for a filter with peak amplitude~.002.
  require(std::isfinite(actual)&&std::isfinite(expected)&&error<=1e-12L,"independent math exceeds tighter absolute1e-12");
}
struct MathematicalFilter {
  long double xx,xy,yy,kx,ky,normal,cx,cy;
  MathematicalFilter(unsigned h,unsigned w,unsigned period,double ratio,double angle) {
    long double pi=acosl(-1.L),ln2=logl(2.L),t=period,l=ratio,c=cosl(angle),s=sinl(angle);
    long double inverse_x=8*ln2/(t*t),inverse_y=inverse_x/(l*l);
    xx=c*c*inverse_x+s*s*inverse_y;
    xy=2*c*s*(inverse_y-inverse_x);
    yy=s*s*inverse_x+c*c*inverse_y;
    kx=2*pi*c/t;ky=-2*pi*s/t;
    normal=4*ln2/(pi*l*t*t);cx=(long double)w/2;cy=(long double)h/2;
  }
  long double value(unsigned y,unsigned x) const {
    long double dx=(long double)x-cx,dy=(long double)y-cy;
    long double quadratic=xx*dx*dx+xy*dx*dy+yy*dy*dy;
    long double phase=kx*dx+ky*dy;
    return normal*expl(-quadratic/2)*cosl(phase);
  }
};
static void fixture(unsigned h,unsigned w,unsigned t,double ratio,double angle) {
  size_t n=size_t(h)*w;
  std::vector<double> field(n+1,std::numeric_limits<double>::quiet_NaN());
  field[n]=123456;
  Parameters p=parameters(h,w,t,ratio,angle);
  gabor_step(h,w,p,field.data());
  require(field[n]==123456,"production writes past final field");
  double* original=generateGaborKernelHost(h,w,t,ratio,angle);
  MathematicalFilter independent(h,w,t,ratio,angle);
  for(unsigned y=0;y<h;++y) for(unsigned x=0;x<w;++x) {
    size_t i=size_t(y)*w+x;exact(field[i],original[i]);close(field[i],independent.value(y,x));
    require(fabsl(field[i])<=independent.normal+1e-15L,"Gaussian carrier envelope maximum");
    if(x>0&&y>0) close(field[i],field[size_t(h-y)*w+(w-x)]);
  }
  // No persistent state/reset: a second physical call overwrites every pixel.
  std::fill(field.begin(),field.begin()+n,123456.);
  gabor_step(h,w,p,field.data());
  for(size_t i=0;i<n;++i) exact(field[i],original[i]);
  std::free(original);
}
static void fixtures() {
  for(unsigned h:{1u,2u,15u,16u,17u,31u,33u})
    for(unsigned w:{1u,2u,15u,16u,17u,32u,35u}) fixture(h,w,13,2.65,45);
  for(double angle:{0.,.3,1.5707963267948966,45.})
    for(double ratio:{.5,1.,2.65}) fixture(33,65,13,ratio,angle);
  fixture(1,1,1,1.,0.);fixture(65,65,12,1.,0.);
  const long double pi=acosl(-1.L),ln2=logl(2.L),scale=4*ln2/(pi*2.65L*13*13);
  std::vector<double> field(256u*256u);
  auto p=parameters(256,256,13,2.65,0.);gabor_step(256,256,p,field.data());
  close(field[128u*256+128],scale);
  close(field[128u*256+141],scale/16);
  close(field[128u*256+154],scale/65536);
  close(field[141u*256+128],scale*expl(-4*ln2/(2.65L*2.65L)));
  long double total=0;
  for(double value:field) total+=value;
  // Continuum Fourier Gaussian integral; lattice aliases and finite tails
  // here are <1e-15 at these widths, not assumed normalized to1 or zero.
  require(fabsl(total-expl(-pi*pi/(4*ln2)))<1e-12L,"Gaussian Fourier integral fixture");
  p=parameters(8,129,13,2.65,0.);field.resize(8u*129u);gabor_step(8,129,p,field.data());
  close(field[4u*129+71],-scale/2); // dx6.5: half-period envelope and carrier.
  p=parameters(32,32,12,1.,0.);field.resize(32u*32u);gabor_step(32,32,p,field.data());
  close(field[16u*32+19],0.L); // quarter-period cosine zero
  fixture(257,259,13,2.65,45.);
}
static void read(FILE* f,void* data,size_t bytes) {require(std::fread(data,1,bytes,f)==bytes,"truncated actual evidence");}
static void actual(const char* path) {
  FILE* f=std::fopen(path,"rb");require(f!=nullptr,"cannot open actual snapshot");
  uint32_t h[5];read(f,h,sizeof(h));
  require(h[0]==0x47414252u&&h[4]==2&&h[1]>0&&h[2]>0&&h[3]>0&&
          uint64_t(h[1])*h[2]<=uint64_t(INT_MAX),"invalid snapshot header");
  unsigned height=h[1],width=h[2];size_t n=size_t(height)*width;
  std::vector<double> host(n),first(n);
  read(f,host.data(),n*8);read(f,first.data(),n*8);
  require(std::fgetc(f)==EOF,"extra snapshot bytes");require(std::fclose(f)==0,"snapshot close failed");
  std::printf("Actual snapshot: host+first=%zu FP64 fields, shape%ux%u, originalrepeat%u (still pending until real native exit)\n",2*n,height,width,h[3]);std::fflush(stdout);
  double* source=generateGaborKernelHost(height,width,13,2.65,45.);
  MathematicalFilter independent(height,width,13,2.65,45.);
  uint64_t nonzero=0,zero=0;
  for(unsigned y=0;y<height;++y) for(unsigned x=0;x<width;++x) {
    size_t i=size_t(y)*width+x;
    exact(host[i],source[i]);exact(first[i],source[i]);
    long double ideal=independent.value(y,x);
    close(host[i],ideal);close(first[i],ideal);
    require(fabsl(first[i])<=independent.normal+1e-15L,"actual envelope invariant");
    if(first[i]==0) ++zero;else ++nonzero;
  }
  std::free(source);
  std::printf("EVERY actual host+first source/math checked; pixels=%zu nonzero=%llu zero=%llu\n",n,(unsigned long long)nonzero,(unsigned long long)zero);
}
int main(int argc,char** argv) try {
  if(argc==1) fixtures();else if(argc==2) actual(argv[1]);
  else throw std::runtime_error("usage: accuracy [closed_actual_snapshot.bin]");
  std::printf("PASS checks=%llu max_independent_abs=%.12Lg\n",(unsigned long long)checks,max_error);return 0;
} catch(const std::exception& e) {std::fprintf(stderr,"accuracy FAIL: %s\n",e.what());return 2;}
