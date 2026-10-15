// Independent test mathematics only. Production always executes the source
// FP32 five-point stencil and all physical iterations; never calls this oracle.
#include "heat2d.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

static uint64_t checks=0;
static void require(bool ok,const char*what){++checks;if(!ok)throw std::runtime_error(what);}
static bool bits(float a,float b){return std::memcmp(&a,&b,4)==0;}
static float delta(){const float sigma=.01;return sigma/(1.0+4.0*sigma);}
static float norm(){const float sigma=.01;return 1.0/(1.0+4.0*sigma);}
static void near(long double actual,long double ideal,const char*what){
  require(std::isfinite(actual)&&std::isfinite(ideal)&&fabsl(actual-ideal)<=1e-2L,what);
}
// glibc rand's additive 31-word recurrence. Independent of libc's state/API.
struct IntegerRand {
  uint32_t words[31];int front=3,rear=0;
  IntegerRand(){int64_t x=123;words[0]=123;
    for(int i=1;i<31;++i){x=(16807*x)%2147483647;words[i]=x;}
    for(int i=0;i<310;++i)next();
  }
  int next(){uint32_t s=words[front]+words[rear];words[front]=s;
    front=(front+1)%31;rear=(rear+1)%31;return s>>1;}
};
struct Input {
  std::vector<int> draws;std::vector<float> values;std::vector<long double> ax,by;
  Input(int nx,int ny):values(size_t(nx)*ny,0),ax(nx,1),by(ny,1){
    IntegerRand g;
    for(int i=0;i<nx;i+=16){int r=g.next();draws.push_back(r);ax[r%nx]=0;}
    for(int i=0;i<ny;i+=16){int r=g.next();draws.push_back(r);by[r%ny]=0;}
    for(int y=0;y<ny;++y)for(int x=0;x<nx;++x)values[size_t(y)*nx+x]=1-ax[x]*by[y];
  }
};
struct Complex {long double r=0,i=0;};
static Complex multiply(Complex a,Complex b){return {a.r*b.r-a.i*b.i,a.r*b.i+a.i*b.r};}
static void transform(Complex*data,int n,bool inverse){
  const long double pi=acosl(-1.L),sign=inverse?1.L:-1.L;
  if(n&(n-1)){
    // Bounded composite/odd fixture shapes, not a production size restriction.
    std::vector<Complex> out(n);
    for(int k=0;k<n;++k)for(int j=0;j<n;++j){long double angle=sign*2*pi*j*k/n;
      Complex z=multiply(data[j],{cosl(angle),sinl(angle)});out[k].r+=z.r;out[k].i+=z.i;}
    for(int k=0;k<n;++k)data[k]=out[k];
  }else{
    for(int i=1,j=0;i<n;++i){int bit=n>>1;for(;j&bit;bit>>=1)j^=bit;j^=bit;if(i<j)std::swap(data[i],data[j]);}
    for(int width=2;width<=n;width*=2){
      long double angle=sign*2*pi/width;Complex root{cosl(angle),sinl(angle)};
      for(int base=0;base<n;base+=width){Complex w{1,0};for(int j=0;j<width/2;++j){
        Complex a=data[base+j],b=multiply(w,data[base+j+width/2]);
        data[base+j]={a.r+b.r,a.i+b.i};data[base+j+width/2]={a.r-b.r,a.i-b.i};w=multiply(w,root);
      }}
    }
  }
  if(inverse)for(int i=0;i<n;++i){data[i].r/=n;data[i].i/=n;}
}
// Independent full discrete evolution diagonalization. The initialized union
// of selected rows/columns is 1-a(x)b(y); not a continuous-PDE approximation.
static std::vector<Complex> spectral(const Input&input,int nx,int ny,int steps){
  std::vector<Complex> a(nx),b(ny),field(size_t(nx)*ny),column(ny);
  std::vector<long double> cx(nx),cy(ny);long double pi=acosl(-1.L);
  for(int x=0;x<nx;++x){a[x].r=input.ax[x];cx[x]=cosl(2*pi*x/nx);}
  for(int y=0;y<ny;++y){b[y].r=input.by[y];cy[y]=cosl(2*pi*y/ny);}
  transform(a.data(),nx,false);transform(b.data(),ny,false);
  for(int y=0;y<ny;++y)for(int x=0;x<nx;++x){
    Complex z=multiply(a[x],b[y]);z.r=-z.r;z.i=-z.i;if(x==0&&y==0)z.r+=size_t(nx)*ny;
    long double eigen=(long double)norm()+2*(long double)delta()*(cx[x]+cy[y]);
    long double power=powl(eigen,steps);field[size_t(y)*nx+x]={z.r*power,z.i*power};
  }
  for(int y=0;y<ny;++y)transform(field.data()+size_t(y)*nx,nx,true);
  for(int x=0;x<nx;++x){
    for(int y=0;y<ny;++y)column[y]=field[size_t(y)*nx+x];
    transform(column.data(),ny,true);
    for(int y=0;y<ny;++y)field[size_t(y)*nx+x]=column[y];
  }
  return field;
}
static void equal_arrays(const std::vector<float>&a,const std::vector<float>&b,const char*what){
  require(a.size()==b.size(),"source array shape");for(size_t i=0;i<a.size();++i)require(bits(a[i],b[i]),what);
}
static void fixtures(){
  // This is a genuinely independent O(n^2) DFT check, not transform roundtrip.
  for(int n: {1,2,4,8,16})for(bool inverse:{false,true}){
    std::vector<Complex> a(n),original(n);for(int j=0;j<n;++j)a[j]=original[j]={j*.3L-.7L,j*.17L};
    transform(a.data(),n,inverse);
    for(int k=0;k<n;++k){Complex expected;for(int j=0;j<n;++j){long double angle=(inverse?1.L:-1.L)*2*acosl(-1.L)*j*k/n;
      Complex z=multiply(original[j],{cosl(angle),sinl(angle)});expected.r+=z.r;expected.i+=z.i;}
      if(inverse){expected.r/=n;expected.i/=n;}
      require(fabsl(a[k].r-expected.r)<1e-12L&&fabsl(a[k].i-expected.i)<1e-12L,"FFT independent direct DFT");
    }
  }
  IntegerRand independent;srand(123);for(int i=0;i<10000;++i)require(rand()==independent.next(),"independent glibc RNG recurrence");
  for(int nx:{1,2,3,16,17,32})for(int ny:{1,2,5,16,31}){
    size_t count=size_t(nx)*ny;std::vector<float> initial(count),a(count),b(count),tmp(count),control(count);
    // Manufactured periodic Fourier field: exact discrete eigenvalue powers.
    for(int y=0;y<ny;++y)for(int x=0;x<nx;++x)initial[size_t(y)*nx+x]=.5L+.25L*cosl(2*acosl(-1.L)*x/nx)*cosl(2*acosl(-1.L)*y/ny);
    a=initial;b=initial;
    long double lambda0=(long double)norm()+4*(long double)delta();
    long double lambda=(long double)norm()+2*(long double)delta()*(cosl(2*acosl(-1.L)/nx)+cosl(2*acosl(-1.L)/ny));
    for(int step=1;step<=33;++step){
      dev_lapl_iter(tmp.data(),a.data(),delta(),norm(),nx,ny);a.swap(tmp);
      reference(control.data(),b.data(),delta(),norm(),nx,ny);b.swap(control);equal_arrays(a,b,"all source fixture phase values");
      for(int y=0;y<ny;++y)for(int x=0;x<nx;++x){long double expected=.5L*powl(lambda0,step)+.25L*powl(lambda,step)*cosl(2*acosl(-1.L)*x/nx)*cosl(2*acosl(-1.L)*y/ny);
        near(a[size_t(y)*nx+x],expected,"manufactured Fourier discrete solution");
        require(a[size_t(y)*nx+x]>=0&&a[size_t(y)*nx+x]<=1,"heat positive maximum principle");}
    }
    // One-step impulse: independently distribute center mass to directed
    // periodic neighbors, counting duplicate neighbors for degenerate axes.
    std::fill(initial.begin(),initial.end(),0);initial[0]=1;std::vector<long double> expected(count);
    expected[0]+=norm();expected[nx==1?0:1]+=delta();expected[nx-1]+=delta();
    expected[ny==1?0:nx]+=delta();expected[size_t(ny-1)*nx]+=delta();
    dev_lapl_iter(tmp.data(),initial.data(),delta(),norm(),nx,ny);
    for(size_t i=0;i<count;++i)near(tmp[i],expected[i],"periodic impulse paths incl corner and duplicate neighbors");
    Input source(nx,ny);a=source.values;tmp.resize(count);
    for(int step=0;step<7;++step){dev_lapl_iter(tmp.data(),a.data(),delta(),norm(),nx,ny);a.swap(tmp);}
    auto math=spectral(source,nx,ny,7);for(size_t i=0;i<count;++i)near(a[i],math[i].r,"independent line-input spectral evolution");
  }
  // Original full repetition count on a bounded fixture, not a reduced native.
  int nx=16,ny=32;Input source(nx,ny);std::vector<float>a=source.values,tmp(a.size());
  for(int step=0;step<1000;++step){dev_lapl_iter(tmp.data(),a.data(),delta(),norm(),nx,ny);a.swap(tmp);}
  auto math=spectral(source,nx,ny,1000);for(size_t i=0;i<a.size();++i)near(a[i],math[i].r,"1000-step discrete Fourier fixture");
  std::printf("independent RNG/direct-DFT/Fourier/manufactured/impulse/maximum-principle and every source phase fixtures PASS\n");
}
static void read_bytes(std::ifstream&in,void*p,size_t bytes){in.read(static_cast<char*>(p),bytes);require(bool(in),"state length/read");}
static void compare_input(std::ifstream&in,const Input&expected,int phase,int nx,int ny,int steps){
  uint64_t h[8],header[8]={0x484541543244ULL,uint64_t(phase),uint64_t(nx),uint64_t(ny),uint64_t(steps),expected.draws.size(),123,32};
  read_bytes(in,h,sizeof(h));require(!std::memcmp(h,header,sizeof(h)),"actual native header/shape/repetitions");
  float coefficients[2];read_bytes(in,coefficients,sizeof(coefficients));require(bits(coefficients[0],delta())&&bits(coefficients[1],norm()),"original coefficient bits");
  std::vector<int> draws(expected.draws.size());read_bytes(in,draws.data(),draws.size()*4);
  for(size_t i=0;i<draws.size();++i)require(draws[i]==expected.draws[i],"all actual native RNG draws and order");
  std::vector<float> actual(expected.values.size());read_bytes(in,actual.data(),actual.size()*4);equal_arrays(actual,expected.values,"all actual defined initial fields");
}
static void compare_spectral(const Input&input,const std::vector<float>&actual,int nx,int ny,int steps){
  auto expected=spectral(input,nx,ny,steps);long double worst=0,max_imag=0,sum=0,energy=0;
  long double min_expected=1e10L,max_expected=-1e10L;
  for(size_t i=0;i<actual.size();++i){long double error=fabsl((long double)actual[i]-expected[i].r);worst=std::max(worst,error);max_imag=std::max(max_imag,fabsl(expected[i].i));
    near(actual[i],expected[i].r,"actual full independent Fourier field at unchanged native tolerance");
    sum+=actual[i];energy+=(long double)actual[i]*actual[i];min_expected=std::min(min_expected,expected[i].r);max_expected=std::max(max_expected,expected[i].r);
    require(actual[i]>=-1e-2f&&actual[i]<=1.01f,"actual maximum principle at native tolerance");
  }
  long double initial_mass=0,initial_energy=0;for(float x:input.values){initial_mass+=x;initial_energy+=(long double)x*x;}
  long double alpha=(long double)norm()+4*(long double)delta();
  // Source rounded coefficient sum need not equal one: retain alpha^steps.
  long double expected_mass=initial_mass*powl(alpha,steps);
  require(fabsl(sum-expected_mass)<=actual.size()*1e-2L,"mass at native per-cell tolerance");
  require(energy<=initial_energy*powl(alpha,2*steps)+actual.size()*1e-2L,"discrete diffusion energy bound");
  std::printf("full independent discrete Fourier steps=%d fields=%zu max_abs_error=%.12Lg max_imag=%.3Lg range=[%.8Lg,%.8Lg] mass=%.15Lg expected_mass=%.15Lg energy=%.15Lg PASS\n",steps,actual.size(),worst,max_imag,min_expected,max_expected,sum,expected_mass,energy);
}
static void verify(const char*prefix,int nx,int ny,int steps){
  Input input(nx,ny);size_t count=input.values.size();
  std::ifstream initial(std::string(prefix)+".0.state",std::ios::binary);require(bool(initial),"initial actual state exists");compare_input(initial,input,0,nx,ny,steps);char extra;require(!initial.read(&extra,1),"initial EOF");
  std::ifstream final(std::string(prefix)+".1.state",std::ios::binary);require(bool(final),"final actual state exists");compare_input(final,input,1,nx,ny,steps);
  std::vector<float>host(count),previous(count),actual(count);read_bytes(final,host.data(),count*4);read_bytes(final,previous.data(),count*4);
  read_bytes(final,actual.data(),count*4);equal_arrays(host,actual,"every actual native final force-free field exact source CPU");
  read_bytes(final,actual.data(),count*4);equal_arrays(previous,actual,"every actual previous pingpong field exact source CPU");require(!final.read(&extra,1),"final EOF");
  reference(actual.data(),previous.data(),delta(),norm(),nx,ny);equal_arrays(actual,host,"final source step from actual previous array");
  compare_spectral(input,host,nx,ny,steps);compare_spectral(input,previous,nx,ny,steps-1);
  std::printf("all actual initial/draws/final/previous source CPU + production arrays checked, fields=%zu PASS\n",count*5);
}
int main(int argc,char**argv)try{
  if(argc==1||(argc==2&&std::string(argv[1])=="--fixtures"))fixtures();
  else if(argc==6&&std::string(argv[1])=="--state"){
    int nx=std::stoi(argv[3]),ny=std::stoi(argv[4]),steps=std::stoi(argv[5]);
    require(nx>0&&ny>0&&steps>0&&uint64_t(nx)*ny<=2147483647,"valid state checker dimensions");verify(argv[2],nx,ny,steps);
  }else throw std::invalid_argument("accuracy [--fixtures|--state prefix nx ny steps]");
  std::printf("checks=%llu PASS\n",(unsigned long long)checks);return 0;
}catch(const std::exception&e){std::fprintf(stderr,"accuracy FAIL: %s checks=%llu\n",e.what(),(unsigned long long)checks);return 1;}
