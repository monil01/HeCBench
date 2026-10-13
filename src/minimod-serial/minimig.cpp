// Source minimod CUDA stencil/PML equations translated to ordinary host loops.
#include "data_setup.h"
#include <vector>
#include <algorithm>
#include <chrono>
#include <cstdio>
void minimod_region(grid_t g,llint xb,llint xe,llint yb,llint ye,llint zb,llint ze,
                    float hx,float hy,float hz,const float *cx,const float *cy,const float *cz,
                    const float *u,float *v,const float *vp,float *phi,const float *eta,bool pml) {
  const llint sx=g.ldimy*g.ldimz,sy=g.ldimz;
  const float center=cx[0]+cy[0]+cz[0];
  for(llint i=xb;i<xe;++i)for(llint j=yb;j<ye;++j)for(llint k=zb;k<ze;++k) {
    llint p=IDX3_grid(i,j,k,g);
    float lap=center*u[p];
    for(llint r=1;r<=4;++r) {
      lap+=cx[r]*(u[p+r*sx]+u[p-r*sx]);
      lap+=cy[r]*(u[p+r*sy]+u[p-r*sy]);
      lap+=cz[r]*(u[p+r]+u[p-r]);
    }
    if(!pml) v[p]=2.f*u[p]+vp[p]*lap-v[p];
    else {
      float ec=eta[p];
      v[p]=((2.f*ec+2.f-ec*ec)*u[p]+(vp[p]*(lap+phi[p])-v[p]))/(2.f*ec+1.f);
      float grad=(eta[p+sx]-eta[p-sx])*(u[p+sx]-u[p-sx])*hx+
                 (eta[p+sy]-eta[p-sy])*(u[p+sy]-u[p-sy])*hy+
                 (eta[p+1]-eta[p-1])*(u[p+1]-u[p-1])*hz;
      phi[p]=(phi[p]-grad)/(1.f+ec);
    }
  }
}
void target(uint steps,double *seconds,grid_t g,llint sx,llint sy,llint sz,
            float hx,float hy,float hz,const float *cx,const float *cy,const float *cz,
            float *u,const float *v,const float *vp,const float *phi,const float *eta,const float *source) {
  size_t count=gridSize(g)/sizeof(float);
  std::vector<float> auxiliary(phi,phi+count);
  std::vector<float> previous(v,v+count);
  float *current=u,*next=previous.data();
  auto start=std::chrono::steady_clock::now();
  for(uint step=1;step<=steps;++step) {
    minimod_region(g,0,g.nx,0,g.ny,g.z1,g.z2,hx,hy,hz,cx,cy,cz,current,next,vp,auxiliary.data(),eta,true);
    minimod_region(g,0,g.nx,g.y1,g.y2,g.z3,g.z4,hx,hy,hz,cx,cy,cz,current,next,vp,auxiliary.data(),eta,true);
    minimod_region(g,g.x1,g.x2,g.y3,g.y4,g.z3,g.z4,hx,hy,hz,cx,cy,cz,current,next,vp,auxiliary.data(),eta,true);
    minimod_region(g,g.x3,g.x4,g.y3,g.y4,g.z3,g.z4,hx,hy,hz,cx,cy,cz,current,next,vp,auxiliary.data(),eta,false);
    minimod_region(g,g.x5,g.x6,g.y3,g.y4,g.z3,g.z4,hx,hy,hz,cx,cy,cz,current,next,vp,auxiliary.data(),eta,true);
    minimod_region(g,0,g.nx,g.y5,g.y6,g.z3,g.z4,hx,hy,hz,cx,cy,cz,current,next,vp,auxiliary.data(),eta,true);
    minimod_region(g,0,g.nx,0,g.ny,g.z5,g.z6,hx,hy,hz,cx,cy,cz,current,next,vp,auxiliary.data(),eta,true);
    // Retain source[1..steps] schedule; explicit zero extension at source[steps].
    next[IDX3_grid(sx,sy,sz,g)]+=source[step];
    std::swap(current,next);
#ifdef DEBUG
    if(step%100==0)printf("time step %u / %u\n",step,steps);
#endif
  }
  *seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
  if(current!=u)std::copy(current,current+count,u);
}
