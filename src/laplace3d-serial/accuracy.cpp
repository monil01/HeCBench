// Independent tests only. Never linked into the benchmark driver.
#include "kernel.h"
#include "reference.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

static uint64_t checks = 0;
static long double max_error = 0;
static void require(bool ok, const char* message) {
  ++checks;
  if (!ok) throw std::runtime_error(message);
}
static void close_math(float actual, long double expected) {
  long double error = fabsl((long double)actual - expected);
  max_error = std::max(max_error, error);
  require(std::isfinite(actual) && std::isfinite(expected) && error <= 1e-3L,
          "independent math exceeds unchanged absolute 1e-3");
}
static bool edge(int x, int y, int z, int nx, int ny, int nz) {
  return !x || !y || !z || x == nx-1 || y == ny-1 || z == nz-1;
}

// Read-only OMP kernel's ordinary host interpretation: independent source CPU
// control, including its sum order and division (not CUDA's rounded sixth).
static void source_step(int nx, int ny, int nz, const float* a, float* b) {
  for (int k=0; k<nz; ++k)
    for (int j=0; j<ny; ++j)
      for (int i=0; i<nx; ++i) {
        int p=i+j*nx+k*nx*ny;
        if (edge(i,j,k,nx,ny,nz)) b[p]=a[p];
        else b[p]=(a[p-1]+a[p+1]+a[p-nx]+a[p+nx]+a[p-nx*ny]+a[p+nx*ny])*1.0f/6.0f;
      }
}

// Mathematical nearest-neighbor averaging operator in a different axis/order
// and long-double arithmetic. This oracle is NOT production/source replay.
static void math_step(int nx, int ny, int nz, const long double* a, long double* b) {
  size_t plane=size_t(nx)*ny;
  for (int z=0; z<nz; ++z)
    for (int y=0; y<ny; ++y)
      for (int x=0; x<nx; ++x) {
        size_t p=size_t(z)*plane+size_t(y)*nx+x;
        if (edge(x,y,z,nx,ny,nz)) b[p]=a[p];
        else {
          long double vertical=a[p-plane]+a[p+plane];
          long double row=a[p-nx]+a[p+nx];
          long double column=a[p-1]+a[p+1];
          b[p]=(vertical+row+column)/6.L;
        }
      }
}
static std::vector<float> initial(int nx, int ny, int nz) {
  std::vector<float> a(size_t(nx)*ny*nz);
  for (int z=0; z<nz; ++z) for (int y=0; y<ny; ++y) for (int x=0; x<nx; ++x)
    a[size_t(z)*nx*ny+y*nx+x]=edge(x,y,z,nx,ny,nz) ? 1.f : 0.f;
  return a;
}
static void exact(const std::vector<float>& a, const std::vector<float>& b) {
  require(a.size()==b.size(), "array size mismatch");
  for (size_t p=0; p<a.size(); ++p)
    require(std::isfinite(a[p]) && std::memcmp(&a[p],&b[p],sizeof(float))==0,
            "source CPU bit mismatch");
}

static void fixture(int nx,int ny,int nz,int kind,int steps) {
  std::vector<float> a(size_t(nx)*ny*nz), b(a.size()), ref(a.size()), refout(a.size());
  std::vector<long double> ideal(a.size()), idealout(a.size());
  long double pi=acosl(-1.L);
  uint32_t rng=0x12345678u;
  for (int z=0; z<nz; ++z) for (int y=0; y<ny; ++y) for (int x=0; x<nx; ++x) {
    size_t p=size_t(z)*nx*ny+y*nx+x;
    long double value=0;
    if (kind==0) value=1.5L;
    if (kind==1) value=(x+2*y-3*z)/16.L;
    if (kind==2) value=(x*x-y*y)/64.L;
    if (kind==3) value=x*y/64.L;
    if (kind==4 && !edge(x,y,z,nx,ny,nz))
      value=sinl(pi*x/(nx-1))*sinl(pi*y/(ny-1))*sinl(pi*z/(nz-1));
    if (kind==5) value=(!edge(x,y,z,nx,ny,nz) && x==nx/2 && y==ny/2 && z==nz/2) ? 1.L:0.L;
    if (kind==6) { rng=1664525u*rng+1013904223u; value=int(rng>>16)/65536.L; }
    if (kind==7) value=(x*x+y*y+z*z)/64.L;
    a[p]=float(value); ideal[p]=a[p];
  }
  ref=a;
  for (int t=0; t<steps; ++t) {
    laplace3d(nx,ny,nz,nx,a.data(),b.data());
    source_step(nx,ny,nz,ref.data(),refout.data());
    math_step(nx,ny,nz,ideal.data(),idealout.data());
    exact(b,refout);
    float lower=*std::min_element(a.begin(),a.end());
    float upper=*std::max_element(a.begin(),a.end());
    for (int z=0; z<nz; ++z) for (int y=0; y<ny; ++y) for (int x=0; x<nx; ++x) {
      size_t p=size_t(z)*nx*ny+y*nx+x;
      close_math(b[p],idealout[p]);
      require(b[p]>=lower-1e-6f && b[p]<=upper+1e-6f,"maximum principle");
      if (edge(x,y,z,nx,ny,nz)) require(b[p]==a[p],"fixed Dirichlet face");
      if (kind<4) close_math(b[p],ideal[p]); // constant/affine/harmonic remain fixed
      if (kind==4) {
        long double lambda=(cosl(pi/(nx-1))+cosl(pi/(ny-1))+cosl(pi/(nz-1)))/3.L;
        long double exactmode=edge(x,y,z,nx,ny,nz) ? 0.L :
          sinl(pi*x/(nx-1))*sinl(pi*y/(ny-1))*sinl(pi*z/(nz-1))*powl(lambda,t+1);
        close_math(b[p],exactmode);
      }
      if (kind==5 && t==0) {
        int distance=std::abs(x-nx/2)+std::abs(y-ny/2)+std::abs(z-nz/2);
        close_math(b[p],distance==1 && !edge(x,y,z,nx,ny,nz) ? 1.L/6.L : 0.L);
      }
      if (kind==7 && std::min({x,y,z,nx-1-x,ny-1-y,nz-1-z})>t)
        close_math(b[p],(x*x+y*y+z*z+t+1)/64.L);
    }
    a.swap(b); ref.swap(refout); ideal.swap(idealout);
  }
}

static void read_header(FILE* f,int& nx,int& ny,int& nz,int& repeat,size_t& n) {
  uint32_t h[6];
  require(std::fread(h,sizeof(h),1,f)==1,"short capture header");
  require(h[0]==0x4c503344u && h[5]==3,"bad capture format");
  require(h[1]>0 && h[2]>0 && h[3]>0 && h[1]<=4096 && h[2]<=4096 && h[3]<=4096 &&
          uint64_t(h[1])*h[2]*h[3]<=uint64_t(INT32_MAX) && h[4]>0 && h[4]<=100000,
          "unsafe capture dimensions");
  nx=int(h[1]);ny=int(h[2]);nz=int(h[3]);repeat=int(h[4]); n=size_t(nx)*ny*nz;
}
static void compare_field(FILE* f,const float* expected,size_t n) {
  float buffer[4096];
  for (size_t offset=0;offset<n;) {
    size_t count=std::min(size_t(4096),n-offset);
    require(std::fread(buffer,sizeof(float),count,f)==count,"short captured field");
    for (size_t i=0;i<count;++i)
      require(std::isfinite(buffer[i]) && std::memcmp(buffer+i,expected+offset+i,4)==0,
              "captured/source FP32 mismatch");
    offset+=count;
  }
}
static void math_field(FILE* f,const long double* expected,size_t n) {
  float buffer[4096];
  for (size_t offset=0;offset<n;) {
    size_t count=std::min(size_t(4096),n-offset);
    require(std::fread(buffer,sizeof(float),count,f)==count,"short independent field");
    for (size_t i=0;i<count;++i) {
      close_math(buffer[i],expected[offset+i]);
      require(buffer[i]>=0 && buffer[i]<=1,"standard maximum principle");
    }
    offset+=count;
  }
}
static void verify_capture(const char* path) {
  FILE* f=std::fopen(path,"rb");
  require(f!=nullptr,"cannot open actual capture");
  int nx,ny,nz,repeat;size_t n;
  read_header(f,nx,ny,nz,repeat,n);
  std::printf("Validating all %zu fields at %dx%dx%d/%d\n",3*n,nx,ny,nz,repeat);
  std::fflush(stdout);
  {
    std::vector<float> a=initial(nx,ny,nz),b(n);
    source_step(nx,ny,nz,a.data(),b.data());
    compare_field(f,b.data(),n); // warmup does not swap
    for (int t=0;t<repeat;++t) { source_step(nx,ny,nz,a.data(),b.data()); a.swap(b); }
    compare_field(f,a.data(),n);
    compare_field(f,b.data(),n);
    require(std::fgetc(f)==EOF,"extra actual data");
  }
  require(std::fseek(f,24,SEEK_SET)==0,"capture rewind failed");
  {
    std::vector<float> seed=initial(nx,ny,nz);
    std::vector<long double> a(seed.begin(),seed.end()),b(n);
    seed.clear(); seed.shrink_to_fit();
    math_step(nx,ny,nz,a.data(),b.data());
    math_field(f,b.data(),n);
    for (int t=0;t<repeat;++t) { math_step(nx,ny,nz,a.data(),b.data()); a.swap(b); }
    math_field(f,a.data(),n);
    math_field(f,b.data(),n);
    require(std::fgetc(f)==EOF,"extra math data");
  }
  require(std::fclose(f)==0,"capture close failed");
}

int main(int argc,char** argv) try {
  if (argc==2) verify_capture(argv[1]);
  else if (argc==1) {
    for (int nx: {1,2,3,7,31,32,33,64})
      for (int ny: {1,2,3,9}) for (int nz: {1,2,3,7}) fixture(nx,ny,nz,6,3);
    for (int kind=0;kind<=7;++kind) fixture(32,11,9,kind,9);
    // Actual source initialization, warmup/no-swap, odd/even ping-pong and
    // native rounded-sixth reference at the source tolerance.
    for (int steps: {1,2,3,10,100}) {
      auto a=initial(32,16,16), ref=a;
      std::vector<float> b(a.size()),out(a.size());
      laplace3d(32,16,16,32,a.data(),b.data());
      for (int t=0;t<steps;++t) {
        laplace3d(32,16,16,32,a.data(),b.data()); a.swap(b);
        reference(32,16,16,ref.data(),out.data()); ref.swap(out);
      }
      for (size_t p=0;p<a.size();++p) close_math(a[p],ref[p]);
    }
  } else throw std::runtime_error("usage: accuracy [full_capture.bin]");
  std::printf("PASS checks=%llu max_abs_error=%.12Lg\n",(unsigned long long)checks,max_error);
  return 0;
} catch (const std::exception& e) { std::fprintf(stderr,"accuracy FAIL: %s\n",e.what()); return 2; }
