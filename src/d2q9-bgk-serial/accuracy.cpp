#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cfloat>
#include <cmath>
#include <string>
#include <vector>
#include <filesystem>
#include "lbm.h"
#include "math_oracle.h"
static double max_population=0,max_macro=0,max_partial=0,max_mass_residual=0;
static void need(bool ok,const char* why) {if(!ok){fprintf(stderr,"FAIL: %s\n",why);exit(1);}}
static void exact(const void* a,const void* b,size_t bytes,const char* why){need(memcmp(a,b,bytes)==0,why);}
static void arrays(std::vector<float>& storage,float* pointers[9],int n) {
  storage.resize(9*n);for(int q=0;q<9;++q) pointers[q]=storage.data()+q*n;
}
static void compare_math(const t_param& p,float* const before[9],float* const after[9],const int* blocked,
                         const float* fields,const float* sums,const int* counts) {
  const int n=p.nx*p.ny,teams=n/128;
  std::vector<double> expected,macro;math_oracle::step(p,before,blocked,expected,macro);
  double mass_before=0,mass_after=0;
  for(int i=0;i<n;++i) {
    const double rho=macro[4*i];need(std::isfinite(rho) && rho>0,"positive finite independent density");
    for(int q=0;q<9;++q) {
      const double value=after[q][i],error=std::fabs(value-expected[9*i+q]);
      need(std::isfinite(value) && error<=64*FLT_EPSILON*rho,"independent every population roundoff bound64eps*rho");
      max_population=std::fmax(max_population,error);mass_before+=before[q][i];mass_after+=value;
    }
    for(int m=0;m<4;++m) {
      const double error=std::fabs(fields[4*i+m]-macro[4*i+m]);max_macro=std::fmax(max_macro,error);
      need(std::isfinite(fields[4*i+m]) && error<=128*FLT_EPSILON*(m==0 ? rho:1),"independent every macro field rounding bound");
    }
  }
  const double residual=std::fabs(mass_after-mass_before);
  max_mass_residual=std::fmax(max_mass_residual,residual);
  need(residual<=64*FLT_EPSILON*mass_before,"one-step mass conservation FP32 forward error");
  for(int team=0;team<teams;++team) {
    double sum=0;int count=0;
    for(int lane=0;lane<128;++lane) {int i=team*128+lane;sum+=macro[4*i+3];count+=!blocked[i];}
    const double error=std::fabs(sums[team]-sum);max_partial=std::fmax(max_partial,error);
    need(counts[team]==count && error<=512*FLT_EPSILON*std::fmax(1.,sum),"independent128lane sum and cell-count reduction");
  }
}
static void fixture(int nx,int ny,int kind,float omega,float accel,int steps) {
  t_param p={nx,ny,steps,10,.1f,accel,omega};const int n=nx*ny,teams=n/128;
  std::vector<float> a_store,b_store,s_store,t_store;
  float *a[9],*b[9],*s[9],*t[9];arrays(a_store,a,n);arrays(b_store,b,n);arrays(s_store,s,n);arrays(t_store,t,n);
  std::vector<int> obstacles(n),counts(teams),source_counts(teams);
  std::vector<float> sums(teams),source_sums(teams),fields(4*n),source_fields(4*n);
  for(int i=0;i<n;++i) {
    obstacles[i]=kind==1 ? (i%11==0):kind==2 ? (i%3==0):kind==3;
    for(int q=0;q<9;++q) {
      const double ux=kind==0 ? 0:.025,uy=kind==0 ? 0:-.01;
      a[q][i]=s[q][i]=float(math_oracle::equilibrium(q,.1+(kind==2 ? (i%7)*.0001:0),ux,uy));
    }
  }
  // Independently exercise negative-population force-precondition rejection.
  if(kind==2) for(int x=0;x<nx;x+=5) a[6][x+(ny-2)*nx]=s[6][x+(ny-2)*nx]=0.0000001f;
  for(int step=0;step<steps;++step) {
    lbm_step(p,a,b,obstacles.data(),sums.data(),counts.data(),0,fields.data());
    source_step(p,s,t,obstacles.data(),source_sums.data(),source_counts.data(),0,source_fields.data());
    for(int q=0;q<9;++q) exact(b[q],t[q],n*sizeof(float),"every sourceCPU output population bitexact");
    exact(fields.data(),source_fields.data(),fields.size()*sizeof(float),"all source macroscopic fields bitexact");
    exact(sums.data(),source_sums.data(),teams*sizeof(float),"source partial sums bitexact");
    exact(counts.data(),source_counts.data(),teams*sizeof(int),"source partial counts exact");
    compare_math(p,a,b,obstacles.data(),fields.data(),sums.data(),counts.data());
    for(int q=0;q<9;++q) {float* v=a[q];a[q]=b[q];b[q]=v;v=s[q];s[q]=t[q];t[q]=v;}
  }
}
static void known_math() {
  double mass=0,mx=0,my=0,xx=0,yy=0,xy=0;
  for(int q=0;q<9;++q) {
    const double w=math_oracle::weight(q),x=math_oracle::cx[q],y=math_oracle::cy[q];
    mass+=w;mx+=w*x;my+=w*y;xx+=w*x*x;yy+=w*y*y;xy+=w*x*y;
    need(math_oracle::opposite[math_oracle::opposite[q]]==q,"known bounceback involution");
  }
  need(std::fabs(mass-1)<1e-15 && std::fabs(mx)<1e-15 && std::fabs(my)<1e-15 && std::fabs(xx-1./3)<1e-15 && std::fabs(yy-1./3)<1e-15 && std::fabs(xy)<1e-15,"D2Q9 isotropic quadrature moments");
  double f[9];for(int q=0;q<9;++q) f[q]=math_oracle::equilibrium(q,.37,.07,-.03);
  double rho,ux,uy;math_oracle::moments(f,rho,ux,uy);
  need(std::fabs(rho-.37)<1e-15 && std::fabs(ux-.07)<1e-15 && std::fabs(uy+.03)<1e-15,"known equilibrium mass and momentum");
  // omega0/source force0 isolates exact periodic streaming and obstacle reversal.
  t_param p={128,3,1,10,.1f,0,0};int n=p.nx*p.ny;
  std::vector<float> a_store,b_store;float *a[9],*b[9];arrays(a_store,a,n);arrays(b_store,b,n);
  std::vector<int> blocked(n),counts(n/128);std::vector<float> sums(n/128);
  for(int i=0;i<n;++i) for(int q=0;q<9;++q) a[q][i]=float((i*9+q+1)*.000001);
  blocked[0]=blocked[127]=blocked[255]=1;
  lbm_step(p,a,b,blocked.data(),sums.data(),counts.data(),0);
  for(int y=0;y<p.ny;++y) for(int x=0;x<p.nx;++x) for(int q=0;q<9;++q) {
    const int i=x+y*p.nx,travel=blocked[i]?math_oracle::opposite[q]:q;
    const int from=(x-math_oracle::cx[travel]+p.nx)%p.nx+((y-math_oracle::cy[travel]+p.ny)%p.ny)*p.nx;
    need(b[q][i]==a[travel][from],"exact labelled periodic streaming and boundary bounceback");
  }
  // Uniform fluid at rest has known force momentum increment2axis+4diagonal.
  p.accel=.005f;
  for(int i=0;i<n;++i) {blocked[i]=0;for(int q=0;q<9;++q) a[q][i]=float(math_oracle::weight(q)*.1);}
  double before_x=0,after_x=0,before_mass=0,after_mass=0;
  lbm_step(p,a,b,blocked.data(),sums.data(),counts.data(),0);
  for(int i=0;i<n;++i) for(int q=0;q<9;++q) {before_x+=a[q][i]*math_oracle::cx[q];after_x+=b[q][i]*math_oracle::cx[q];before_mass+=a[q][i];after_mass+=b[q][i];}
  float amp=p.density*p.accel;
  double injected=p.nx*(2*(amp*(1.f/9.f))+4*(amp*(1.f/36.f)));
  double quantized_impulse=0,quantized_mass=0;
  for(int q:{1,3,5,6,7,8}) {
    const float increment=(q<5 ? amp*(1.f/9.f):amp*(1.f/36.f))*math_oracle::cx[q];
    const float rounded=float(double(a[q][0])+double(increment));
    const double change=double(rounded)-a[q][0];
    quantized_mass+=p.nx*change;quantized_impulse+=p.nx*change*math_oracle::cx[q];
  }
  need(after_x-before_x==quantized_impulse && after_mass-before_mass==quantized_mass,"known force exact FP32-rounded impulse and mass, not relaxed tolerance");
  printf("knownforce: exactrounded_dx=%.17g ideal_dx=%.17g source_rounding_delta=%.17g mass_delta=%.17g\n",quantized_impulse,injected,quantized_impulse-injected,quantized_mass);
}
static void fixtures() {
  static_assert(sizeof(float)==4 && sizeof(int)==4,"source FP32/int32 evidence schema");
  known_math();size_t cases=0;
  for(int nx:{128,256,384}) for(int ny:{2,3,7}) for(int kind:{0,1,2,3})
    for(float omega:{.5f,1.f,1.85f}) for(float accel:{0.f,.005f,4.f}) {fixture(nx,ny,kind,omega,accel,3);++cases;}
  printf("fixtures PASS: %zu shapes/obstacle/relaxation/force cases,3steps each; every9population/macro/reduction sourceCPUbitexact and independentpush/momentmath; known isotropy/equilibrium/mass/momentum/labelled periodicstream/bounce\n",cases);
}
static void readfile(const std::string& path,void* data,size_t bytes) {
  FILE* f=fopen(path.c_str(),"rb");need(f,"actual evidence open");
  need(fread(data,1,bytes,f)==bytes && fgetc(f)==EOF,"actual evidence exact schema");need(fclose(f)==0,"evidence close");
}
static void full(const char* directory) {
  const std::string dir=std::string(directory)+"/";
  t_param p={256,256,80000,10,.1f,.005f,1.85f};const int n=p.nx*p.ny,teams=n/128;
  std::vector<t_speed> initial(n),actual_final(n);std::vector<int> obstacles(n);
  readfile(dir+"initial.bin",initial.data(),n*sizeof(t_speed));readfile(dir+"final.bin",actual_final.data(),n*sizeof(t_speed));readfile(dir+"obstacles.bin",obstacles.data(),n*sizeof(int));
  std::vector<float> a_store,b_store;float *a[9],*b[9];arrays(a_store,a,n);arrays(b_store,b,n);
  for(int i=0;i<n;++i) for(int q=0;q<9;++q) {
    float expected=q==0 ? p.density*4.f/9.f:q<5 ? p.density/9.f:p.density/36.f;
    need(initial[i].speeds[q]==expected,"all actual initial9populations exact original FP32 weights");a[q][i]=expected;
  }
  FILE* sums=fopen((dir+"partial.bin").c_str(),"rb");FILE* counts=fopen((dir+"counts.bin").c_str(),"rb");
  need(sums && counts,"actual all-step reduction evidence open");
  std::vector<float> sum(teams),actual_sum(teams),fields(4*n),averages(p.maxIters),snapshot(13*n);
  std::vector<int> count(teams),actual_count(teams);readfile(dir+"averages.bin",averages.data(),averages.size()*sizeof(float));
  const int selected[]={1,2,999,1000,1001,40000,79999,80000};size_t stage=0;
  for(int step=1;step<=p.maxIters;++step) {
    const bool selected_step=stage<8 && step==selected[stage];
    source_step(p,a,b,obstacles.data(),sum.data(),count.data(),0,selected_step ? fields.data():nullptr);
    need(fread(actual_sum.data(),sizeof(float),teams,sums)==size_t(teams) && fread(actual_count.data(),sizeof(int),teams,counts)==size_t(teams),"all actual team reductions present");
    exact(sum.data(),actual_sum.data(),teams*sizeof(float),"every actual timestep/team partial sum sourceCPUbitexact");
    exact(count.data(),actual_count.data(),teams*sizeof(int),"every actual timestep/team cell count sourceexact");
    float total=0;int total_cells=0;for(int team=0;team<teams;++team){total+=sum[team];total_cells+=count[team];}
    need(averages[step-1]==total/total_cells,"every actual host ordered average sourceexact");
    if(selected_step) {
      readfile(dir+"stage-"+std::to_string(step)+".bin",snapshot.data(),snapshot.size()*sizeof(float));
      for(int q=0;q<9;++q) exact(snapshot.data()+q*n,b[q],n*sizeof(float),"all actual selected9populations sourceCPUbitexact");
      exact(snapshot.data()+9*n,fields.data(),fields.size()*sizeof(float),"all actual selectedmacro fields sourcebitexact");
      // Previous source state matches native selected history; consecutive final
      // pair79999/80000 also supplies independently observed actual input/output.
      compare_math(p,a,b,obstacles.data(),fields.data(),sum.data(),count.data());
      printf("actual full selected step%d source+independent PASS\n",step);fflush(stdout);++stage;
    }
    for(int q=0;q<9;++q){float* temp=a[q];a[q]=b[q];b[q]=temp;}
  }
  need(stage==8 && fgetc(sums)==EOF && fgetc(counts)==EOF,"all80000 source steps and exact reduction schema");fclose(sums);fclose(counts);
  for(int i=0;i<n;++i) for(int q=0;q<9;++q) need(actual_final[i].speeds[q]==a[q][i],"all actual final9populations source exact");
  // Original OMP CPU output/reynolds helpers, literal source with symbol names
  // changed only, generate a separate expected text output in owned evidence.
  for(int i=0;i<n;++i) for(int q=0;q<9;++q) initial[i].speeds[q]=a[q][i];
  printf("SOURCE_REYNOLDS %.12E\n",source_reynolds(p,initial.data(),obstacles.data()));
  auto previous=std::filesystem::current_path();
  auto output=std::filesystem::absolute(std::filesystem::path(directory)/"source-output");
  std::filesystem::create_directories(output);std::filesystem::current_path(output);
  need(source_write(p,initial.data(),obstacles.data(),averages.data())==0,"original CPU text output helper");
  std::filesystem::current_path(previous);
  printf("FULL PASS:65536cells*9final populations,8full9population+4macro snapshots,40960000team sums/counts,80000hostaverages; all80000physical source steps; exactsourceCPU+independent selected operators\n");
}
int main(int argc,char** argv) {
  fixtures();if(argc==2) full(argv[1]);else need(argc==1,"accuracy [full-evidence-directory]");
  printf("independent max_population_abs=%.12g max_macro_abs=%.12g max_partial_abs=%.12g max_onestep_mass_residual=%.12g\n",max_population,max_macro,max_partial,max_mass_residual);
}
