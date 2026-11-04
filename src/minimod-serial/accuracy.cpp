// Independent double direct-stencil oracle; never calls the production RHS.
#define main minimod_cli_main
#include "main.cpp"
#undef main
#include <vector>
void minimod_region(grid_t,llint,llint,llint,llint,llint,llint,float,float,float,
 const float*,const float*,const float*,const float*,float*,const float*,float*,const float*,bool);
static void need(bool yes,const char *s) {
  if(!yes){fprintf(stderr,"FAIL %s\n",s);exit(1);}
}
static size_t idx(const grid_t &g,llint i,llint j,llint k) {
  return size_t((i+4)*g.ldimy+j+4)*g.ldimz+k+4;
}
static bool absorbing(const grid_t &g,llint i,llint j,llint k) {
  return i<g.ndampx||i>=g.nx-g.ndampx||j<g.ndampy||j>=g.ny-g.ndampy||k<g.ndampz||k>=g.nz-g.ndampz;
}
static void oracle(const grid_t &g,const std::vector<double>&u,std::vector<double>&v,
 const std::vector<float>&vp,std::vector<double>&phi,const std::vector<float>&eta,
 const float *cx,const float *cy,const float *cz,float hx,float hy,float hz) {
  for(llint i=0;i<g.nx;++i)for(llint j=0;j<g.ny;++j)for(llint k=0;k<g.nz;++k) {
    size_t p=idx(g,i,j,k);
    double lap=double(float(cx[0]+cy[0]+cz[0]))*u[p];
    // Full direct convolution, independently indexed by coordinate/dimension.
    for(int axis=0;axis<3;++axis)for(llint r=1;r<=4;++r) {
      llint di=axis==0?r:0,dj=axis==1?r:0,dk=axis==2?r:0;
      const float *coef=axis==0?cx:axis==1?cy:cz;
      lap+=double(coef[r])*(u[idx(g,i+di,j+dj,k+dk)]+u[idx(g,i-di,j-dj,k-dk)]);
    }
    if(!absorbing(g,i,j,k))v[p]=2*u[p]+double(vp[p])*lap-v[p];
    else {
      double e=eta[p],old=phi[p],gradient=0;
      v[p]=((2*e+2-e*e)*u[p]+(double(vp[p])*(lap+old)-v[p]))/(2*e+1);
      for(int axis=0;axis<3;++axis) {
        llint di=axis==0,dj=axis==1,dk=axis==2;
        size_t hi=idx(g,i+di,j+dj,k+dk),lo=idx(g,i-di,j-dj,k-dk);
        gradient+=(double(eta[hi])-eta[lo])*(u[hi]-u[lo])*(axis==0?hx:axis==1?hy:hz);
      }
      phi[p]=(old-gradient)/(1+e);
    }
  }
}
static double error=0;
static void close_value(float actual,double expected) {
  double scaled=std::abs(double(actual)-expected)/std::max(1.,std::abs(expected));
  error=std::max(error,scaled);need(std::isfinite(actual)&&scaled<=1e-3,"strict default numerical tolerance");
}
int main() {
  size_t compared=0;
  for(llint n:{55,56,63}) {
    grid_t g=init_grid(n,n,n,10,10);size_t count=gridSize(g)/sizeof(float);
    std::vector<float>u(count),v(count),phi(count),eta(count),vp(count);
    for(size_t p=0;p<count;++p) {
      u[p]=float(sin(double(p%113)*.1));v[p]=float(cos(double(p%79)*.1)*.1);
      phi[p]=float(sin(double(p%47))*.01);eta[p]=float(p%17)*.001f;vp[p]=.7f;
    }
    float cx[5],cy[5],cz[5];init_coef(20,cx);init_coef(23,cy);init_coef(17,cz);
    float hx=1.f/1600,hy=1.f/(4*23*23),hz=1.f/(4*17*17);
    std::vector<double>du(u.begin(),u.end()),dv(v.begin(),v.end()),dp(phi.begin(),phi.end());
    oracle(g,du,dv,vp,dp,eta,cx,cy,cz,hx,hy,hz);
    minimod_region(g,0,n,0,n,0,27,hx,hy,hz,cx,cy,cz,u.data(),v.data(),vp.data(),phi.data(),eta.data(),true);
    minimod_region(g,0,n,0,27,27,n-27,hx,hy,hz,cx,cy,cz,u.data(),v.data(),vp.data(),phi.data(),eta.data(),true);
    minimod_region(g,0,27,27,n-27,27,n-27,hx,hy,hz,cx,cy,cz,u.data(),v.data(),vp.data(),phi.data(),eta.data(),true);
    minimod_region(g,27,n-27,27,n-27,27,n-27,hx,hy,hz,cx,cy,cz,u.data(),v.data(),vp.data(),phi.data(),eta.data(),false);
    minimod_region(g,n-27,n,27,n-27,27,n-27,hx,hy,hz,cx,cy,cz,u.data(),v.data(),vp.data(),phi.data(),eta.data(),true);
    minimod_region(g,0,n,n-27,n,27,n-27,hx,hy,hz,cx,cy,cz,u.data(),v.data(),vp.data(),phi.data(),eta.data(),true);
    minimod_region(g,0,n,0,n,n-27,n,hx,hy,hz,cx,cy,cz,u.data(),v.data(),vp.data(),phi.data(),eta.data(),true);
    for(llint i=0;i<n;++i)for(llint j=0;j<n;++j)for(llint k=0;k<n;++k) {
      size_t p=idx(g,i,j,k);close_value(v[p],dv[p]);close_value(phi[p],dp[p]);compared+=2;
    }
    init_coef(20,cx);init_coef(20,cy);init_coef(20,cz);
    float dt=compute_dt_sch(cx,cy,cz);std::fill(eta.begin(),eta.end(),0);
    init_eta(g,dt,eta.data());
    // Independent closed-form one-dimensional quadratic PML profile.
    auto profile=[&](llint x) {
      double param=double(dt)*3*4500*log(1000.)/(2*27*20);
      llint level=x<27?27-x:(x>=n-25?x-(n-25)+1:0);
      return param*double(level*level)/729;
    };
    for(llint i=0;i<n;++i)for(llint j=0;j<n;++j)for(llint k=0;k<n;++k) {
      close_value(eta[idx(g,i,j,k)],profile(i)+profile(j)+profile(k));++compared;
    }
    std::fill(vp.begin(),vp.end(),POW2(2000.f*dt));
    for(uint steps:{1u,2u,5u}) {
      std::fill(u.begin(),u.end(),0);std::fill(v.begin(),v.end(),0);std::fill(phi.begin(),phi.end(),0);
      std::vector<float>source(steps+1,0);gaussian_source(steps+1,dt,source.data());
      du.assign(count,0);dv.assign(count,0);dp.assign(count,0);
      for(uint step=1;step<=steps;++step) {
        oracle(g,du,dv,vp,dp,eta,cx,cy,cz,1.f/1600,1.f/1600,1.f/1600);
        dv[idx(g,n/2,n/2,n/2)]+=source[step];du.swap(dv);
      }
      double seconds=0;target(steps,&seconds,g,n/2,n/2,n/2,1.f/1600,1.f/1600,1.f/1600,
        cx,cy,cz,u.data(),v.data(),vp.data(),phi.data(),eta.data(),source.data());
      need(seconds>0,"actual positive measured time");
      for(llint i=0;i<n;++i)for(llint j=0;j<n;++j)for(llint k=0;k<n;++k) {
        close_value(u[idx(g,i,j,k)],du[idx(g,i,j,k)]);++compared;
      }
    }
  }
  printf("PASS independent double PDE/PML/source/buffer oracle: %zu values,3 grids,1/2/5 steps; maximum scaled error %.9g <=1e-3\n",compared,error);
}
