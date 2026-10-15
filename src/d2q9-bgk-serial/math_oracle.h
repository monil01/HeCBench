#pragma once
// Independent test-only push-stream/moment-polynomial operator in wide math.
// No production or source-control collision/streaming routines are called.
#include <cmath>
#include <vector>
#include "lbm.h"
namespace math_oracle {
static const int cx[9]={0,1,0,-1,0,1,-1,-1,1};
static const int cy[9]={0,0,1,0,-1,1,1,-1,-1};
static const int opposite[9]={0,3,4,1,2,7,8,5,6};
inline double weight(int q) {return q==0 ? 4.0/9:q<5 ? 1.0/9:1.0/36;}
inline double equilibrium(int q,double rho,double ux,double uy) {
  const double dot=cx[q]*ux+cy[q]*uy;
  return weight(q)*rho*(1+3*dot+4.5*dot*dot-1.5*(ux*ux+uy*uy));
}
inline void moments(const double* f,double& rho,double& ux,double& uy) {
  rho=0;ux=0;uy=0;
  for(int q=0;q<9;++q) {rho+=f[q];ux+=cx[q]*f[q];uy+=cy[q]*f[q];}
  ux/=rho;uy/=rho;
}
inline void step(const t_param& p,float* const in[9],const int* obstacles,
                 std::vector<double>& out,std::vector<double>& fields) {
  const int n=p.nx*p.ny;
  std::vector<double> forced(9*n),streamed(9*n);
  // Forcing amplitudes themselves are source FP32 input constants; all
  // redistribution, push streaming, collision and moments below are wide.
  const float amplitude=p.density*p.accel;
  const double axis=amplitude*(1.f/9.f),diagonal=amplitude*(1.f/36.f);
  for(int i=0;i<n;++i) for(int q=0;q<9;++q) forced[9*i+q]=in[q][i];
  for(int x=0;x<p.nx;++x) {
    const int i=x+(p.ny-2)*p.nx;
    if(!obstacles[i] && in[3][i]>axis && in[6][i]>diagonal && in[7][i]>diagonal) {
      forced[9*i+1]+=axis;forced[9*i+3]-=axis;
      for(int q=5;q<9;++q) forced[9*i+q]+=cx[q]*diagonal;
    }
  }
  for(int y=0;y<p.ny;++y) for(int x=0;x<p.nx;++x) for(int q=0;q<9;++q) {
    const int destx=(x+cx[q]+p.nx)%p.nx,desty=(y+cy[q]+p.ny)%p.ny;
    streamed[9*(destx+desty*p.nx)+q]=forced[9*(x+y*p.nx)+q];
  }
  out.resize(9*n);fields.resize(4*n);
  for(int i=0;i<n;++i) {
    double rho,ux,uy;moments(streamed.data()+9*i,rho,ux,uy);
    for(int q=0;q<9;++q) {
      const double population=streamed[9*i+q];
      out[9*i+q]=obstacles[i] ? streamed[9*i+opposite[q]]:
          population+double(p.omega)*(equilibrium(q,rho,ux,uy)-population);
    }
    moments(out.data()+9*i,rho,ux,uy);
    fields[4*i]=rho;fields[4*i+1]=ux;fields[4*i+2]=uy;
    fields[4*i+3]=obstacles[i] ? 0:std::sqrt(ux*ux+uy*uy);
  }
}
}
