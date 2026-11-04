// Actual source CPU exact comparison AND independent mathematical test oracles.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <stdexcept>
#include <algorithm>
#include <malloc.h>
#include "file.h"
#include "computeQ.cpp"
#include "source_q.hpp"

static void require(bool ok,const char* what) {
  if(!ok)throw std::runtime_error(what);
}
static void mathematics(int nk,int nx,const float* kx,const float* ky,const float* kz,
                        const float* x,const float* y,const float* z,const float* pr,
                        const float* pi,const float* real,const float* imag) {
  long double worst=0;
  for(int pixel=0;pixel<nx;++pixel) {
    long double a=0,b=0,total=0,phase_bound=0;
    for(int k=0;k<nk;++k) {
      // Independent extended-precision complex Fourier formula, no production
      // tile/network/float accumulation or source trig body called here.
      long double dot=(long double)kx[k]*x[pixel]+(long double)ky[k]*y[pixel]+(long double)kz[k]*z[pixel];
      long double phase=2*acosl(-1.L)*dot;
      long double mag=(long double)pr[k]*pr[k]+(long double)pi[k]*pi[k];
      a+=mag*cosl(phase);b+=mag*sinl(phase);total+=mag;
      phase_bound+=mag*(fabsl((long double)kx[k]*x[pixel])+fabsl((long double)ky[k]*y[pixel])+fabsl((long double)kz[k]*z[pixel]));
    }
    long double error=std::max(fabsl(a-real[pixel]),fabsl(b-imag[pixel]));
    // Separate fixture accuracy uses the runbook default1e-3*max(1,|truth|).
    // No production tolerance/precision is changed to make this pass.
    require(fabsl(a-real[pixel])<=0.001L*std::max(1.L,fabsl(a))&&
            fabsl(b-imag[pixel])<=0.001L*std::max(1.L,fabsl(b)),
            "independent long-double Fourier formula component tolerance");
    worst=std::max(worst,error);
    (void)total;(void)phase_bound;
  }
  std::printf("PASS independent Fourier math nK=%d nX=%d max_abs=%.9Lg\n",nk,nx,worst);
}
static void fixtures() {
  int cases=0;
  for(int nk:{1,2,3,255,256,257,1023,1024,1025,2048,2049})
    for(int nx:{1,2,255,256,257}) {
      std::vector<float>kx(nk),ky(nk),kz(nk),pr(nk),pi(nk),mag(nk),refmag(nk);
      std::vector<float>x(nx),y(nx),z(nx),r(nx),i(nx),sr(nx),si(nx);
      std::vector<kValues>k(nk);std::vector<source_reference::kValues>sk(nk);
      for(int j=0;j<nk;++j) {
        kx[j]=((j*7)%29-14)*0.03125f;ky[j]=((j*11)%31-15)*0.015625f;kz[j]=((j*13)%23-11)*0.0625f;
        pr[j]=(j%7-3)*0.125f;pi[j]=(j%5-2)*0.0625f;
      }
      for(int j=0;j<nx;++j){x[j]=(j%13-6)*0.03125f;y[j]=(j%17-8)*0.0625f;z[j]=(j%19-9)*0.015625f;}
      computePhiMag(nk,pr.data(),pi.data(),mag.data());
      source_reference::phi(nk,pr.data(),pi.data(),refmag.data());
      require(!std::memcmp(mag.data(),refmag.data(),4*nk),"all source PhiMag bits");
      for(int j=0;j<nk;++j){k[j]={kx[j],ky[j],kz[j],mag[j]};sk[j]={kx[j],ky[j],kz[j],refmag[j]};}
      kValues tile[1024];
      computeQ_GPU(nk,nx,x.data(),y.data(),z.data(),k.data(),tile,r.data(),i.data());
      if(nk%2==0||nk<=1024) {
        source_reference::q(nk,nx,x.data(),y.data(),z.data(),sk.data(),sr.data(),si.data());
        require(!std::memcmp(r.data(),sr.data(),4*nx)&&!std::memcmp(i.data(),si.data(),4*nx),"actual CUDA source CPU exact Q arrays, all pixels");
      }
      mathematics(nk,nx,kx.data(),ky.data(),kz.data(),x.data(),y.data(),z.data(),pr.data(),pi.data(),r.data(),i.data());
      ++cases;
    }
  // Closed-form fixtures: origin, zero phi, zero trajectory, quarter-cycle
  // cancellation, purely imaginary Phi weights and negative coordinates.
  float x[]={0,.25f,.5f,-.25f},zero[4]={},r[4]={},i[4]={};
  kValues k[]={{1,0,0,1},{-1,0,0,1}},tile[1024];
  computeQ_GPU(2,4,x,zero,zero,k,tile,r,i);
  require(r[0]==2&&std::fabs(r[1])<1e-6&&std::fabs(r[2]+2)<1e-6&&std::fabs(r[3])<1e-6,"analytic Fourier quartercycle/cancellation");
  for(float v:i)require(std::fabs(v)<1e-6,"analytic conjugate pair imaginary cancellation");
  for(kValues& v:k)v.PhiMag=0;
  std::fill(r,r+4,0);std::fill(i,i+4,0);
  computeQ_GPU(2,4,x,zero,zero,k,tile,r,i);
  for(int j=0;j<4;++j)require(r[j]==0&&i[j]==0,"analytic zero-weight Q");
  std::printf("PASS %d complete independent fixtures:45 defined-source exact shapes and10 corrected-undefined odd-tail math shapes\n",cases);
}
static void source_file(char* input,char* output) {
  int nk,nx;float *kx,*ky,*kz,*x,*y,*z,*pr,*pi;
  inputData(input,&nk,&nx,&kx,&ky,&kz,&x,&y,&z,&pr,&pi);
  require(nk%2==0||nk<=1024,"source oracle undefined odd multi-tile source shape");
  std::vector<float>p(nk),r(nx),i(nx);
  source_reference::phi(nk,pr,pi,p.data());
  std::vector<source_reference::kValues>k(nk);
  for(int j=0;j<nk;++j)k[j]={kx[j],ky[j],kz[j],p[j]};
  source_reference::q(nk,nx,x,y,z,k.data(),r.data(),i.data());
  outputData(output,r.data(),i.data(),nx);
  for(float* ptr:{kx,ky,kz,x,y,z,pr,pi})free(ptr);
  std::printf("PASS actual source CPU full file nK=%d nX=%d\n",nk,nx);
}
int main(int argc,char** argv) try {
  if(argc==1)fixtures();
  else {require(argc==4&&!std::strcmp(argv[1],"source"),"accuracy CLI");source_file(argv[2],argv[3]);}
  return 0;
} catch(const std::exception& e){std::fprintf(stderr,"FAIL %s\n",e.what());return 1;}
