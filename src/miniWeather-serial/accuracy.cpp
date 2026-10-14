// Independent mathematical fixtures; optional separately derived OMP CPU source.
#include <vector>
#include <cstring>
#include <limits>
#define main production_entry
#include "main.cpp"
#undef main
#ifdef MINIWEATHER_SOURCE_REFERENCE
namespace original {
#define main original_entry
#include MINIWEATHER_SOURCE_REFERENCE
#undef main
}
#endif

static unsigned long long checks=0;
static void require(bool b,const char *what) {
  if(!b) { fprintf(stderr,"FAIL: %s\n",what); exit(1); }
}
static void exact(double a,double b,const char *what) {
  ++checks;
  if(!isfinite(a)||!isfinite(b)||memcmp(&a,&b,sizeof(a))) {
    fprintf(stderr,"FAIL %s value %llu: %a != %a\n",what,checks,a,b); exit(1);
  }
}
static size_t ix(int v,int k,int i) {
  return ((size_t)v*(nz+4)+k)*(nx+4)+i;
}
static void start(int x,int z,int spec) {
  nx_glob=x; nz_glob=z; sim_time=600; data_spec_int=spec; direction_switch=1;
  init(nullptr,nullptr);
#ifdef MINIWEATHER_SOURCE_REFERENCE
  original::nx_glob=x; original::nz_glob=z; original::sim_time=600;
  original::data_spec_int=spec; original::direction_switch=1;
  original::init(nullptr,nullptr);
#endif
}
static void finish() {
  finalize();
#ifdef MINIWEATHER_SOURCE_REFERENCE
  original::finalize();
#endif
}
static void all_state(const char *label) {
#ifdef MINIWEATHER_SOURCE_REFERENCE
  const size_t n=(size_t)(nx+4)*(nz+4)*4;
  for(size_t j=0;j<n;++j) exact(state[j],original::state[j],label);
  for(size_t j=0;j<n;++j) exact(state_tmp[j],original::state_tmp[j],label);
#else
  (void)label;
#endif
}

// Analytic boundary extension, using unmodified pre-exchange fields, not halos.
static double sample(const std::vector<double>& a,int v,int k,int i,int dir) {
  if(dir==DIR_X) { i=(i-2+nx)%nx+2; return a[ix(v,k,i)]; }
  if(k>=2 && k<nz+2) return a[ix(v,k,i)];
  if(v!=ID_WMOM) return a[ix(v,k<2?2:nz+1,i)];
  if(k<2 && data_spec_int==DATA_SPEC_MOUNTAIN) {
    const double x=(i-2+0.5)*dx, width=xlen/8;
    if(fabs(x-xlen/4)<width) {
      const double loc=(x-xlen/4)/width;
      return -pi*cos(pi*loc/2)*sin(pi*loc/2)*10/dx*a[ix(ID_UMOM,2,i)];
    }
  }
  return 0.;
}
static double expected_halo(const std::vector<double>& a,int v,int k,int i,int dir) {
  double val=sample(a,v,k,i,dir);
  if(dir==DIR_X && i<2 && data_spec_int==DATA_SPEC_INJECTION &&
     fabs((k-2+0.5)*dz-3*zlen/4)<=zlen/16) {
    const double r=sample(a,ID_DENS,k,i,dir)+hy_dens_cell[k];
    if(v==ID_UMOM) val=r*50.;
    if(v==ID_RHOT) val=r*298.-hy_dens_theta_cell[k];
  }
  return val;
}
static void math_rhs(const std::vector<double>& before,int dir) {
  // Reconstruct every interface independently, opposite traversal to production.
  std::vector<double> faces((size_t)4*(nz+1)*(nx+1),0.);
  const int nk=dir==DIR_X?nz:nz+1, ni=dir==DIR_X?nx+1:nx;
  const double h=dir==DIR_X?dx:dz, visc=-hv_beta*h/(16*dt);
  for(int k=nk-1;k>=0;--k) for(int i=ni-1;i>=0;--i) {
    double q[4], third[4];
    for(int v=0;v<4;++v) {
      double s[4];
      for(int j=0;j<4;++j) s[j]=expected_halo(before,v,dir==DIR_X?k+2:k+j,
                                            dir==DIR_X?i+j:i+2,dir);
      q[v]=-s[0]/12+7*s[1]/12+7*s[2]/12-s[3]/12;
      third[v]=-s[0]+3*s[1]-3*s[2]+s[3];
    }
    const double rho=q[0]+(dir==DIR_X?hy_dens_cell[k+2]:hy_dens_int[k]);
    const double u=q[1]/rho;
    double w=q[2]/rho;
    const double theta=(q[3]+(dir==DIR_X?hy_dens_theta_cell[k+2]:hy_dens_theta_int[k]))/rho;
    double pressure=C0*pow(rho*theta,gamm);
    if(dir==DIR_Z) { pressure-=hy_pressure_int[k]; if(k==0||k==nz) { w=0.; third[0]=0.; } }
    double f[4];
    if(dir==DIR_X) {
      f[0]=rho*u-visc*third[0]; f[1]=rho*u*u+pressure-visc*third[1];
      f[2]=rho*u*w-visc*third[2]; f[3]=rho*u*theta-visc*third[3];
    } else {
      f[0]=rho*w-visc*third[0]; f[1]=rho*w*u-visc*third[1];
      f[2]=rho*w*w+pressure-visc*third[2]; f[3]=rho*w*theta-visc*third[3];
    }
    for(int v=0;v<4;++v) {
      const size_t pos=((size_t)v*(nz+1)+k)*(nx+1)+i;
      faces[pos]=f[v]; exact(flux[pos],f[v],"independent interface flux");
    }
  }
  for(int v=0;v<4;++v) for(int k=0;k<nz;++k) for(int i=0;i<nx;++i) {
    const size_t pos=((size_t)v*(nz+1)+k)*(nx+1)+i;
    double rhs=-(faces[pos+(dir==DIR_X?1:nx+1)]-faces[pos])/h;
    if(dir==DIR_Z && v==2) rhs-=before[ix(0,k+2,i+2)]*grav;
    exact(tend[((size_t)v*nz+k)*nx+i],rhs,"independent flux divergence/gravity");
  }
  // Divergence theorem, including the intentionally OPEN injection boundary.
  long double net=0, scale=0, boundary=0;
  for(int k=0;k<nz;++k) for(int i=0;i<nx;++i) {
    const double rhs=tend[k*nx+i]; net+=rhs; scale+=fabs(rhs);
  }
  if(dir==DIR_X) for(int k=0;k<nz;++k)
    boundary-=((long double)faces[k*(nx+1)+nx]-faces[k*(nx+1)])/h;
  else for(int i=0;i<nx;++i)
    boundary-=((long double)faces[nz*(nx+1)+i]-faces[i])/h;
  require(fabsl(net-boundary)<=1e-12L*(1+scale),"density divergence/boundary flux balance");
}
static void stages(int x,int z,int spec) {
  start(x,z,spec); all_state("source initialization");
#ifdef MINIWEATHER_SOURCE_REFERENCE
  for(int k=0;k<nz+4;++k) {
    exact(hy_dens_cell[k],original::hy_dens_cell[k],"cell background density");
    exact(hy_dens_theta_cell[k],original::hy_dens_theta_cell[k],"cell background theta");
  }
  for(int k=0;k<=nz;++k) {
    exact(hy_dens_int[k],original::hy_dens_int[k],"interface density");
    exact(hy_dens_theta_int[k],original::hy_dens_theta_int[k],"interface theta");
    exact(hy_pressure_int[k],original::hy_pressure_int[k],"interface pressure");
  }
#endif
  for(int dir=DIR_X;dir<=DIR_Z;++dir) {
    std::vector<double> before(state,state+(size_t)(nx+4)*(nz+4)*4);
    if(dir==DIR_X) set_halo_values_x(state); else set_halo_values_z(state);
    for(int v=0;v<4;++v) {
      if(dir==DIR_X) for(int k=2;k<nz+2;++k) for(int i=0;i<nx+4;++i)
        exact(state[ix(v,k,i)],expected_halo(before,v,k,i,dir),"cyclic/injection halo");
      else for(int k=0;k<nz+4;++k) for(int i=0;i<nx+4;++i)
        exact(state[ix(v,k,i)],expected_halo(before,v,k,i,dir),"rigid/mountain halo");
    }
    if(dir==DIR_X) compute_tendencies_x(state,flux,tend); else compute_tendencies_z(state,flux,tend);
    math_rhs(before,dir);
#ifdef MINIWEATHER_SOURCE_REFERENCE
    if(dir==DIR_X) { original::set_halo_values_x(original::state); original::compute_tendencies_x(original::state,original::flux,original::tend); }
    else { original::set_halo_values_z(original::state); original::compute_tendencies_z(original::state,original::flux,original::tend); }
    all_state("source halos");
    for(int v=0;v<4;++v) for(int k=0;k<(dir==DIR_X?nz:nz+1);++k)
      for(int i=0;i<(dir==DIR_X?nx+1:nx);++i) {
        size_t j=((size_t)v*(nz+1)+k)*(nx+1)+i;
        exact(flux[j],original::flux[j],"source interface flux");
      }
    for(int j=0;j<nx*nz*4;++j) exact(tend[j],original::tend[j],"source tendency");
#endif
  }
  // Both alternating direction orders, all six RK substeps checked explicitly.
  for(int step=0;step<3;++step) {
    for(int axis=0;axis<2;++axis) for(int rk=0;rk<3;++rk) {
      const int dir=((step%2)^axis)?DIR_Z:DIR_X;
      double *forcing=rk==0?state:state_tmp, *out=rk==2?state:state_tmp;
      semi_discrete_step(state,forcing,out,dt/(3-rk),dir,flux,tend);
#ifdef MINIWEATHER_SOURCE_REFERENCE
      original::semi_discrete_step(original::state,rk==0?original::state:original::state_tmp,
        rk==2?original::state:original::state_tmp,original::dt/(3-rk),dir,original::flux,original::tend);
#endif
      all_state("source every RK substep");
    }
  }
  // Exercise the actual timestep dispatcher too, not only manual RK calls.
  for(int step=0;step<2;++step) {
    perform_timestep(state,state_tmp,flux,tend,dt);
#ifdef MINIWEATHER_SOURCE_REFERENCE
    original::perform_timestep(original::state,original::state_tmp,original::flux,original::tend,original::dt);
#endif
    all_state("source timestep dispatcher");
  }
  double m,e; reductions(m,e);
  long double lm=0,le=0;
  for(int k=0;k<nz;++k) for(int i=0;i<nx;++i) {
    long double rho=(long double)state[ix(0,k+2,i+2)]+hy_dens_cell[k+2];
    long double u=state[ix(1,k+2,i+2)]/rho,w=state[ix(2,k+2,i+2)]/rho;
    long double theta=((long double)state[ix(3,k+2,i+2)]+hy_dens_theta_cell[k+2])/rho;
    long double pressure=(long double)C0*powl(rho*theta,gamm);
    long double temp=theta/powl(p0/pressure,(long double)rd/cp);
    lm+=rho*dx*dz; le+=(rho*(u*u+w*w)+rho*cv*temp)*dx*dz;
  }
  require(fabsl(m-lm)/lm<1e-12L && fabsl(e-le)/le<1e-12L,"independent mass/energy");
#ifdef MINIWEATHER_SOURCE_REFERENCE
  double om,oe; original::reductions(om,oe); exact(m,om,"source mass"); exact(e,oe,"source energy");
#endif
  printf("fixture grid=%dx%d spec=%d mass_relerr=%.3Le energy_relerr=%.3Le PASS\n",x,z,spec,fabsl(m-lm)/lm,fabsl(e-le)/le);
  finish();
}
static void analytic() {
  for(int z=-100;z<=10100;z+=50) {
    double rho,theta; hydro_const_theta(z,rho,theta);
    long double exner=1.L-(long double)grav*z/((long double)cp*300);
    long double pressure=(long double)p0*powl(exner,(long double)cp/rd);
    long double r=powl(pressure/C0,1.L/gamm)/300;
    require(fabsl(rho-r)/r<1e-14L && theta==300.,"analytic hydrostatic atmosphere");
    // dp/dz=-rho*g follows from the Exner power law (source rounded constants).
    long double dpdz=-(long double)p0*powl(exner,(long double)cp/rd-1)*grav/(rd*300);
    require(fabsl(dpdz+rho*grav)<1e-12L,"hydrostatic pressure gradient");
  }
  exact(sample_ellipse_cosine(10000,2000,3,10000,2000,2000,2000),3.,"thermal centre");
  exact(sample_ellipse_cosine(20000,2000,3,10000,2000,2000,2000),0.,"thermal exterior");
  // A cubic whose four cell averages interpolate exactly to its interface value.
  double avg[4];
  for(int j=0;j<4;++j) { double a=j-2,b=j-1; avg[j]=(b*b*b*b-a*a*a*a)/4; }
  exact(-avg[0]/12+7*avg[1]/12+7*avg[2]/12-avg[3]/12,0.,"manufactured cubic interpolation");
  exact(-avg[0]+3*avg[1]-3*avg[2]+avg[3],6.,"manufactured cubic third difference");
  require(check_output(1e-9,-4.5e-5),"source tolerance boundary accepted");
  require(!check_output(1.00001e-9,-1e-5),"mass threshold rejected");
  require(!check_output(0.,-4.50001e-5),"energy threshold rejected");
  require(!check_output(0.,0.),"nonnegative energy rejected");
  require(!check_output(std::numeric_limits<double>::quiet_NaN(),-1e-5),"mass NaN rejected");
  require(!check_output(0.,std::numeric_limits<double>::quiet_NaN()),"energy NaN rejected");
  require(!check_output(std::numeric_limits<double>::infinity(),-1e-5),"infinity rejected");
}
static void manufactured() {
  start(16,4,DATA_SPEC_TURBULENCE);
  // Exact rest atmosphere: zero perturbations, zero winds, no random turbulence
  // (the original random-number calls are commented out).
  for(size_t j=0;j<(size_t)(nx+4)*(nz+4)*4;++j) state[j]=0.;
  set_halo_values_x(state); compute_tendencies_x(state,flux,tend);
  for(int j=0;j<nx*nz*4;++j) require(tend[j]==0.,"hydrostatic rest horizontal balance");
  set_halo_values_z(state); compute_tendencies_z(state,flux,tend);
  double worst=0;
  for(int j=0;j<nx*nz*4;++j) { require(isfinite(tend[j]),"finite rest tendency"); if(fabs(tend[j])>worst) worst=fabs(tend[j]); }
  require(worst<1e-12,"hydrostatic rest vertical balance");
  // Cubic density cell averages: third difference is exactly 6/4096;
  // zero velocity gives constant artificial-viscosity mass flux and zero RHS.
  for(int k=0;k<nz+4;++k) for(int i=0;i<nx+4;++i) {
    const double a=i-2,b=i-1;
    state[ix(0,k,i)]=(b*b*b*b-a*a*a*a)/16384.;
  }
  compute_tendencies_x(state,flux,tend);
  const double expected=-(-hv_beta*dx/(16*dt))*(6./4096.);
  for(int k=0;k<nz;++k) {
    for(int i=0;i<=nx;++i) exact(flux[k*(nx+1)+i],expected,"manufactured cubic density flux");
    for(int i=0;i<nx;++i) require(tend[k*nx+i]==0.,"manufactured zero cubic divergence");
  }
  printf("manufactured rest vertical maximum=%.17g, cubic flux=%.17g PASS\n",worst,expected);
  finish();
}
int main() {
  analytic(); manufactured();
  for(int spec=1;spec<=6;++spec) {
    stages(2,2,spec); stages(7,5,spec); stages(16,9,spec);
  }
  stages(400,200,DATA_SPEC_THERMAL);
  printf("PASS %llu exact stage/math FP64 checks; independent hydrostatic/mass/energy/manufactured fixtures\n",checks);
}
