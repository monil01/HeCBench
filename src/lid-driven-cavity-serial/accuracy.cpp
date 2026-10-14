// Tests only: actual source-kernel CPU reconstruction plus independent physics.
#include <vector>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <cmath>
#define CAVITY_AUDIT
#define main cavity_original_driver
#include "main.cpp"
#undef main
#include "source_cpu.h"

static unsigned long long checks = 0, sor_steps = 0;
static const int cells = (NUM+2)*(NUM+2), pressures = (NUM+2)*(NUM/2+2);
static const int teams = NUM*NUM/(2*BLOCK_SIZE);
struct State {
  std::vector<Real> U,V,FF,GG,PR,PB,PS,RES,UM,VM;
  State(): U(cells),V(cells),FF(cells),GG(cells),PR(pressures),PB(pressures),
           PS(teams),RES(teams),UM(teams),VM(teams) {}
};
static State reference;
static Real ref_time=0, ref_umax=2, ref_vmax=1e-10, pnorm=1;
static bool converged=false;
static int previous_iteration=0;

static void require(bool condition, const char *label, int index=-1)
{
  ++checks;
  if (!condition) {
    fprintf(stderr,"FAIL %s index=%d checks=%llu\n",label,index,checks);
    exit(1);
  }
}
static void same(const Real *actual,const std::vector<Real> &expected,const char *label)
{
  for (size_t k=0;k<expected.size();++k)
    require(std::isfinite(actual[k]) && std::memcmp(actual+k,&expected[k],sizeof(Real))==0,label,(int)k);
}
static void close_math(long double actual,long double expected,const char *label,int index)
{
  // Source has convergence tolerance, not an accuracy tolerance. Runbook default
  // abs error <=1e-3*max(1,abs(expected)); source-CPU checks above are BIT-EXACT.
  require(std::isfinite(actual) && std::isfinite(expected) &&
          fabsl(actual-expected)<=1e-3L*fmaxl(1,fabsl(expected)),label,index);
}
static int xy(int x,int y) { return x*(NUM+2)+y; }
static int pr(int x,int y) { return x*(NUM/2+2)+y; }
static Real pressure(const State &s,int x,int y)
{
  return ((x+y)&1) ? s.PB[pr(x,(y+1)/2)] : s.PR[pr(x,(y+1)/2)];
}

static void cpu_stage(State &s,int stage,Real dt)
{
  switch(stage) {
    case 0: src_set_BCs_host(s.U.data(),s.V.data()); break;
    case 1: src_calculate_F(dt,s.U.data(),s.V.data(),s.FF.data()); break;
    case 2: src_calculate_G(dt,s.U.data(),s.V.data(),s.GG.data()); break;
    case 3: src_sum_pressure(s.PR.data(),s.PB.data(),s.PS.data()); break;
    case 4: src_set_horz_pres_BCs(s.PR.data(),s.PB.data()); break;
    case 5: src_set_vert_pres_BCs(s.PR.data(),s.PB.data()); break;
    case 6: src_red_kernel(dt,s.FF.data(),s.GG.data(),s.PB.data(),s.PR.data()); break;
    case 7: src_black_kernel(dt,s.FF.data(),s.GG.data(),s.PR.data(),s.PB.data()); break;
    case 8: src_calc_residual(dt,s.FF.data(),s.GG.data(),s.PR.data(),s.PB.data(),s.RES.data()); break;
    case 9: src_calculate_u(dt,s.FF.data(),s.PR.data(),s.PB.data(),s.U.data(),s.UM.data()); break;
    case 10: src_calculate_v(dt,s.GG.data(),s.PR.data(),s.PB.data(),s.V.data(),s.VM.data()); break;
    case 11: src_set_BCs(s.U.data(),s.V.data()); break;
  }
}
static void compare_stage(int stage,const State &expected,Real *u,Real *v,Real *F,Real *G,
                          Real *pres_red,Real *pres_black,Real *pres_sum,Real *res_arr,
                          Real *max_u_arr,Real *max_v_arr)
{
  if(stage==0 || stage==9 || stage==11 || stage==12) same(u,expected.U,"u full-state");
  if(stage==0 || stage==10 || stage==11 || stage==12) same(v,expected.V,"v full-state");
  if(stage==0 || stage==1 || stage==12) same(F,expected.FF,"F full-state");
  if(stage==0 || stage==2 || stage==12) same(G,expected.GG,"G full-state");
  if(stage==0 || stage==4 || stage==5 || stage==6 || stage==12) same(pres_red,expected.PR,"red full-state");
  if(stage==0 || stage==4 || stage==5 || stage==7 || stage==12) same(pres_black,expected.PB,"black full-state");
  if(stage==0 || stage==3 || stage==12) same(pres_sum,expected.PS,"pressure tree");
  if(stage==0 || stage==8 || stage==12) same(res_arr,expected.RES,"residual tree");
  if(stage==0 || stage==9 || stage==12) same(max_u_arr,expected.UM,"u max tree");
  if(stage==0 || stage==10 || stage==12) same(max_v_arr,expected.VM,"v max tree");
}

// Full original driver observer: independently advance source-derived CPU
// state, never supply production data or a manufactured result to the solver.
void cavityAudit(int stage,int iteration,Real dt,Real *u,Real *v,Real *F,Real *G,
                 Real *pres_red,Real *pres_black,Real *pres_sum,Real *res_arr,
                 Real *max_u_arr,Real *max_v_arr)
{
  if(stage==1) {
    Real diffusive=.5*Re_num/(1/(dx*dx)+1/(dy*dy));
    Real expected_dt=tau*fmin(diffusive,fmin(dx/ref_umax,dy/ref_vmax));
    if(ref_time+expected_dt>=.001) expected_dt=.001-ref_time;
    require(dt==expected_dt,"original adaptive/CFL/final timestep");
  }
  if(stage==4) {
    require(iteration==previous_iteration+1 && !converged,"original SOR continuation");
  }
  cpu_stage(reference,stage,dt);
  compare_stage(stage,reference,u,v,F,G,pres_red,pres_black,pres_sum,res_arr,max_u_arr,max_v_arr);
  if(stage==3) {
    Real sum=0;
    for(int k=0;k<teams;++k) sum+=reference.PS[k];
    pnorm=sqrt(sum/(Real)(NUM*NUM));
    if(pnorm<.0001) pnorm=1;
    previous_iteration=0;
    converged=false;
  }
  if(stage==8) {
    Real sum=0;
    for(int k=0;k<teams;++k) sum+=reference.RES[k];
    converged=sqrt(sum/(Real)(NUM*NUM))/pnorm<.001;
    previous_iteration=iteration;
    ++sor_steps;
    if(sor_steps%10000==0) {
      printf("AUDIT progress SOR=%llu source/stage checks=%llu\n",sor_steps,checks);
      fflush(stdout);
    }
  }
  if(stage==9)
    require((converged && iteration==previous_iteration) ||
            (!converged && iteration==1000001),"original SOR stopping criterion/limit");
  if(stage==11) {
    ref_umax=ref_vmax=1e-10;
    for(int k=0;k<teams;++k) {
      ref_umax=fmax(ref_umax,reference.UM[k]);
      ref_vmax=fmax(ref_vmax,reference.VM[k]);
    }
    ref_time+=dt;
  }
  if(stage==12) require(ref_time==.001,"entire original time interval");
}

// Execute the actual production headers for isolated, nonuniform stage tests.
static void production_stage(State &s,int stage,Real dt)
{
  Real *u=s.U.data(),*v=s.V.data(),*F=s.FF.data(),*G=s.GG.data();
  Real *pres_red=s.PR.data(),*pres_black=s.PB.data(),*pres_sum=s.PS.data();
  Real *res_arr=s.RES.data(),*max_u_arr=s.UM.data(),*max_v_arr=s.VM.data();
  if(stage==0) set_BCs_host(u,v);
  if(stage==1) {
    #include "calculate_F.h"
  }
  if(stage==2) {
    #include "calculate_G.h"
  }
  if(stage==3) {
    #include "sum_pressure.h"
  }
  if(stage==4) {
    #include "set_horz_pres_BCs.h"
  }
  if(stage==5) {
    #include "set_vert_pres_BCs.h"
  }
  if(stage==6) {
    #include "red_kernel.h"
  }
  if(stage==7) {
    #include "black_kernel.h"
  }
  if(stage==8) {
    #include "calc_residual.h"
  }
  if(stage==9) {
    #include "calculate_u.h"
  }
  if(stage==10) {
    #include "calculate_v.h"
  }
  if(stage==11) {
    #include "set_BCs.h"
  }
}

static long double squared_flux(long double a,long double b)
{
  return (a+b)*(a+b)+(long double)mix_param*fabsl(a+b)*(a-b);
}
static long double cross_flux(long double speed_sum,long double a,long double b)
{
  return speed_sum*(a+b)+(long double)mix_param*fabsl(speed_sum)*(a-b);
}
static long double rhs(const State &s,int x,int y,Real dt)
{
  return (((long double)s.FF[xy(x,y)]-s.FF[xy(x-1,y)])/dx+
          ((long double)s.GG[xy(x,y)]-s.GG[xy(x,y-1)])/dy)/dt;
}
static long double laplace(const State &s,int x,int y)
{
  return ((long double)pressure(s,x+1,y)-2*pressure(s,x,y)+pressure(s,x-1,y))/(dx*dx)+
         ((long double)pressure(s,x,y+1)-2*pressure(s,x,y)+pressure(s,x,y-1))/(dy*dy);
}

static void mathematical_stage(const State &before,const State &after,int stage,Real dt)
{
  if(stage==0 || stage==11) {
    for(int k=1;k<NUM;++k) {
      require(after.U[xy(0,k)]==0 && after.U[xy(NUM,k)]==0,"normal side-wall u");
      require(after.V[xy(k,0)]==0 && after.V[xy(k,NUM)]==0,"normal horizontal-wall v");
      require(after.U[xy(k,0)]==-after.U[xy(k,1)],"bottom tangential reflection");
      require(after.U[xy(k,NUM+1)]==2-after.U[xy(k,NUM)],"unit-speed lid reflection");
      require(after.V[xy(0,k)]==-after.V[xy(1,k)],"left tangential reflection");
      require(after.V[xy(NUM+1,k)]==-after.V[xy(NUM,k)],"right tangential reflection");
    }
  }
  if(stage==5) {
    for(int k=1;k<=NUM;++k) {
      require(pressure(after,k,0)==pressure(after,k,1),"pressure bottom Neumann");
      require(pressure(after,k,NUM+1)==pressure(after,k,NUM),"pressure top Neumann");
      require(pressure(after,0,k)==pressure(after,1,k),"pressure left Neumann");
      require(pressure(after,NUM+1,k)==pressure(after,NUM,k),"pressure right Neumann");
    }
  }
  for(int x=1;x<=NUM;++x) for(int y=1;y<=NUM;++y) {
    const int k=xy(x,y);
    if(stage==1 && x<NUM) {
      long double a=before.U[k],e=before.U[xy(x+1,y)],w=before.U[xy(x-1,y)];
      long double n=before.U[xy(x,y+1)],s=before.U[xy(x,y-1)];
      long double diffusion=((e-2*a+w)/(dx*dx)+(n-2*a+s)/(dy*dy))/Re_num;
      long double advx=(squared_flux(a,e)-squared_flux(w,a))/(4*dx);
      long double advy=(cross_flux((long double)before.V[k]+before.V[xy(x+1,y)],a,n)-
                       cross_flux((long double)before.V[xy(x,y-1)]+before.V[xy(x+1,y-1)],s,a))/(4*dy);
      close_math(after.FF[k],a+dt*(diffusion-advx-advy+gx),"independent F flux/stencil",k);
    }
    if(stage==2 && y<NUM) {
      long double a=before.V[k],e=before.V[xy(x+1,y)],w=before.V[xy(x-1,y)];
      long double n=before.V[xy(x,y+1)],s=before.V[xy(x,y-1)];
      long double diffusion=((e-2*a+w)/(dx*dx)+(n-2*a+s)/(dy*dy))/Re_num;
      long double advy=(squared_flux(a,n)-squared_flux(s,a))/(4*dy);
      long double advx=(cross_flux((long double)before.U[k]+before.U[xy(x,y+1)],a,e)-
                       cross_flux((long double)before.U[xy(x-1,y)]+before.U[xy(x-1,y+1)],w,a))/(4*dx);
      close_math(after.GG[k],a+dt*(diffusion-advy-advx+gy),"independent G flux/stencil",k);
    }
    if((stage==6 && (x+y)%2==0) || (stage==7 && (x+y)%2!=0)) {
      long double neighbors=((long double)pressure(before,x+1,y)+pressure(before,x-1,y))/(dx*dx)+
                            ((long double)pressure(before,x,y+1)+pressure(before,x,y-1))/(dy*dy);
      long double value=(1-(long double)omega)*pressure(before,x,y)+
                        omega*(neighbors-rhs(before,x,y,dt))/(2/(dx*dx)+2/(dy*dy));
      close_math(pressure(after,x,y),value,"independent full-grid red/black SOR",k);
    }
    if(stage==9 && x<NUM)
      close_math(after.U[k],(long double)before.FF[k]-dt*((long double)pressure(before,x+1,y)-pressure(before,x,y))/dx,
                 "independent u pressure gradient",k);
    if(stage==10 && y<NUM)
      close_math(after.V[k],(long double)before.GG[k]-dt*((long double)pressure(before,x,y+1)-pressure(before,x,y))/dy,
                 "independent v pressure gradient",k);
  }
  if(stage==3 || stage==8) {
    for(int team=0;team<teams;++team) {
      long double sum=0;
      for(int lane=0;lane<BLOCK_SIZE;++lane) {
        int gid=team*BLOCK_SIZE+lane,x=gid/(NUM/2)+1,r=gid%(NUM/2)+1;
        if(stage==3) {
          long double red=before.PR[pr(x,r)],black=before.PB[pr(x,r)];
          sum+=red*red+black*black;
        } else {
          int yr=2*r-(x&1),yb=2*r-((x+1)&1);
          long double red=laplace(before,x,yr)-rhs(before,x,yr,dt);
          long double black=laplace(before,x,yb)-rhs(before,x,yb,dt);
          sum+=red*red+black*black;
        }
      }
      close_math(stage==3?after.PS[team]:after.RES[team],sum,"independent pressure/residual sum",team);
    }
  }
}

static void fixtures()
{
  for(int fixture=0;fixture<4;++fixture) {
    State actual,expected;
    for(int x=0;x<NUM+2;++x) for(int y=0;y<NUM+2;++y) {
      Real a=fixture==0?0:fixture==1?.125:fixture==2?(x-2*y)/4096.:
             ((x*37+y*19)%101-50)/1024.;
      actual.U[xy(x,y)]=a; actual.V[xy(x,y)]=-a*.5;
    }
    for(int x=0;x<NUM+2;++x) for(int r=0;r<NUM/2+2;++r) {
      actual.PR[pr(x,r)]=fixture==0?0:((x*13+r*7)%97-48)/4096.;
      actual.PB[pr(x,r)]=fixture==0?0:((x*11+r*23)%89-44)/4096.;
    }
    expected=actual;
    const Real dt=.0002;
    for(int stage=0;stage<=11;++stage) {
      State before=actual;
      production_stage(actual,stage,dt);
      cpu_stage(expected,stage,dt);
      compare_stage(stage,expected,actual.U.data(),actual.V.data(),actual.FF.data(),actual.GG.data(),
                    actual.PR.data(),actual.PB.data(),actual.PS.data(),actual.RES.data(),actual.UM.data(),actual.VM.data());
      mathematical_stage(before,actual,stage,dt);
      if(fixture==0 && stage==1) {
        for(int x=1;x<NUM;++x)
          close_math(actual.FF[xy(x,NUM)],dt*2/(Re_num*dy*dy),"known stationary initial lid diffusion",x);
        for(int x=1;x<NUM;++x) for(int y=1;y<NUM;++y)
          require(actual.FF[xy(x,y)]==0,"zero initial interior momentum");
      }
      // Projection/divergence identity is valid away from physical boundaries.
      // Don't assert a generic conservation law across stale source ghost cells.
      if(stage==10) for(int x=2;x<NUM;++x) for(int y=2;y<NUM;++y) {
        long double divergence=((long double)actual.U[xy(x,y)]-actual.U[xy(x-1,y)])/dx+
                               ((long double)actual.V[xy(x,y)]-actual.V[xy(x,y-1)])/dy;
        close_math(divergence,dt*(rhs(actual,x,y,dt)-laplace(actual,x,y)),
                   "valid interior projection-divergence identity",xy(x,y));
      }
    }
    printf("fixture %d all stages/full state/source CPU/independent physics PASS\n",fixture);
  }
}

static void check_output()
{
  FILE *file=fopen("velocity_gpu.dat","r");
  require(file!=nullptr,"owned .dat exists");
  char header[64];
  require(fgets(header,sizeof header,file) && strcmp(header,"#x\ty\tu\tv\n")==0,"original .dat header");
  for(int row=0;row<NUM;++row) for(int col=0;col<NUM;++col) {
    double x,y,uv,vv;
    require(fscanf(file,"%lf%lf%lf%lf",&x,&y,&uv,&vv)==4,"entire output shape");
    // Preserve source output's NUM stride, NOT the padded physical-field stride.
    Real ue=(reference.U[col*NUM+row]+(col?reference.U[(col-1)*NUM+row]:0))/2.;
    Real ve=(reference.V[col*NUM+row]+(row?reference.V[col*NUM+row-1]:0))/2.;
    char rendered[128]; double rounded_x,rounded_y,rounded_u,rounded_v;
    snprintf(rendered,sizeof rendered,"%f %f %f %f",(col+.5)*dx,(row+.5)*dy,ue,ve);
    require(sscanf(rendered,"%lf%lf%lf%lf",&rounded_x,&rounded_y,&rounded_u,&rounded_v)==4,"oracle output formatting");
    require(x==rounded_x && y==rounded_y && uv==rounded_u && vv==rounded_v,"every source output component");
  }
  char tail[2]; require(fscanf(file,"%1s",tail)==EOF,"no output tail");
  fclose(file);
}
int main(int argc,char **argv)
{
  static_assert(NUM==512 && BLOCK_SIZE==128 && sizeof(Real)==8,"original standard/precision");
  fixtures();
  if(argc==2 && strcmp(argv[1],"--fixtures")==0) {
    printf("PASS %llu fixture checks (not full native)\n",checks);
    return 0;
  }
  char name[]="source-CPU-full-state-audit"; char *args[]={name,nullptr};
  require(cavity_original_driver(1,args)==0,"original full driver exit");
  check_output();
  printf("PASS %llu full standard/state/stage/math/output checks; SOR=%llu; source CPU bit-exact\n",checks,sor_steps);
  return 0;
}
