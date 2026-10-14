// Offline, mathematically separate long-double reconstruction of recorded MD
// states. Does not include any MCMD production/reference helper or force code.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
struct AtomState { int id,frozen; std::string name; double p[6],x[3],f[3],v[3],ov[3],torque[3],dip[3]; };
struct MolState { int id,frozen; std::string name; double mass,inertia,com[3],f[3],v[3],ov[3],
  torque[3],angle[3],w[3],acc[3],oldacc[3],diff[3]; std::vector<AtomState> atoms; };
struct State { int step,n; double c[14]; std::vector<MolState> mol; };
static unsigned long long checks=0,scalars=0;
static long double worst=0;
static void need(bool ok,const char *label) { ++checks;if(!ok){fprintf(stderr,"FAIL %llu %s\n",checks,label);exit(1);} }
static void near(long double got,long double expected,const char *label) {
  long double err=fabsl(got-expected)/fmaxl(1,fabsl(expected));if(err>worst)worst=err;
  need(std::isfinite(got)&&std::isfinite(expected)&&err<=1e-3L,label);
}
static void values(FILE *f,double *a,int n) {
  for(int i=0;i<n;++i){need(fscanf(f,"%la",a+i)==1,"snapshot scalar present");
    need(std::isfinite(a[i]),"all recorded state scalars finite");++scalars;}
}
static bool read_state(FILE *f,State &s) {
  char tag[80],name[80];size_t count,atoms;
  if(fscanf(f,"%79s",tag)==EOF)return false;
  need(strcmp(tag,"MCMD-state-v1")==0,"snapshot magic");
  need(fscanf(f,"%zu %d %d",&count,&s.n,&s.step)==3,"snapshot extent");
  values(f,s.c,14);s.mol.resize(count);size_t total=0;
  for(auto &m:s.mol) {
    need(fscanf(f,"%79s %d %d %zu %79s",tag,&m.id,&m.frozen,&atoms,name)==5&&strcmp(tag,"M")==0,"molecule record");
    m.name=name;values(f,&m.mass,1);values(f,&m.inertia,1);
    values(f,m.com,3);values(f,m.f,3);values(f,m.v,3);values(f,m.ov,3);
    values(f,m.torque,3);values(f,m.angle,3);values(f,m.w,3);values(f,m.acc,3);
    values(f,m.oldacc,3);values(f,m.diff,3);m.atoms.resize(atoms);total+=atoms;
    for(auto &a:m.atoms) {
      need(fscanf(f,"%79s %d %d %79s",tag,&a.id,&a.frozen,name)==4&&strcmp(tag,"A")==0,"atom record");
      a.name=name;values(f,a.p,6);values(f,a.x,3);values(f,a.f,3);
      values(f,a.v,3);values(f,a.ov,3);values(f,a.torque,3);values(f,a.dip,3);
    }
  }
  need(total==size_t(s.n),"all actual atoms covered");return true;
}
static long double norm2(const double *v){long double s=0;for(int k=0;k<3;++k)s+=(long double)v[k]*v[k];return s;}
static void rotate(long double *v,int axis,long double angle) {
  // Independent cyclic-plane matrix multiplication.
  int i=(axis+1)%3,j=(axis+2)%3;
  long double x=v[i],y=v[j],c=cosl(angle),s=sinl(angle);
  v[i]=c*x-s*y;v[j]=s*x+c*y;
}
static void physical_state(const State &s) {
  need(s.n==3371&&s.mol.size()==955,"original standard extent excludes 8 visualization-box records");
  size_t oct=0,water=0;long double kinetic=0,thermal=0;
  for(const auto &m:s.mol) {
    oct+=m.name=="OCT";water+=m.name=="H2O";
    long double com[3]={},force[3]={},torque[3]={},mass=0;
    for(const auto &a:m.atoms){mass+=a.p[0];for(int k=0;k<3;++k){com[k]+=a.p[0]*(long double)a.x[k];force[k]+=a.f[k];}}
    near(m.mass,mass,"sum of actual atomic masses");
    for(int k=0;k<3;++k){near(m.com[k],com[k]/mass,"whole-state COM");near(m.f[k],force[k],"whole-state force sum");}
    for(const auto &a:m.atoms) {
      long double d[3];for(int k=0;k<3;++k)d[k]=(long double)a.x[k]-m.com[k];
      long double rot2=0;
      for(int k=0;k<3;++k){int i=(k+1)%3,j=(k+2)%3;
        torque[k]+=d[i]*a.f[j]-d[j]*a.f[i];
        near(a.torque[k],d[i]*a.f[j]-d[j]*a.f[i],"all atomic torques");
        long double cross=d[i]*m.w[j]-d[j]*m.w[i];rot2+=cross*cross;}
      kinetic+=.5L*a.p[0]*1.660539040427164e-27L/1.3806488e-23L*1e10L*rot2;
    }
    for(int k=0;k<3;++k)near(m.torque[k],torque[k],"whole-state molecular torque");
    kinetic+=.5L*m.mass*1.660539040427164e-27L/1.3806504e-23L*1e10L*norm2(m.v);
    long double prototype_mass=m.name=="OCT"?2*15.0345L+6*14.02658L:18.016L;
    thermal+=prototype_mass*norm2(m.v)*1.660539040427164e-27L;
  }
  need(oct==22&&water==933,"authentic original species coverage");
  if(s.step==0||s.step==10){near(s.c[10],kinetic,"independent complete kinetic energy from translational and cross-product rotational motion");
    near(s.c[11],thermal*1e10L/(955*6*1.3806504e-23L)*5730/5731,"independent full-system source temperature and NH DOF factor");
    near(s.c[13],s.c[9]+kinetic,"total energy");
    near(s.c[12],3371.L/125000*298*136.2526912069476L,"source GPU path pressure: zero virial, not physical virial validation");}
}
static void initial_rng(const State &s) {
  uint64_t state=(uint64_t(123)<<16)|0x330e;
  for(const char *species:{"OCT","H2O"})for(const auto &m:s.mol)if(m.name==species) {
    long double mass=m.name=="OCT"?2*15.0345L+6*14.02658L:18.016L;
    long double speed=1e-5L*sqrtl(1.3806504e-23L*298*6/(mass*1.660539040427164e-27L))/sqrtl(3.L);
    for(int k=0;k<3;++k){state=(state*UINT64_C(0x5deece66d)+11)&UINT64_C(0xffffffffffff);
      near(m.v[k],state>(UINT64_C(1)<<47)?speed:-speed,"whole-standard independent RNG thermal initial state");}
  }
}
static void transition(const State &a,const State &b) {
  need(b.step==a.step+1,"no missing timesteps");near(b.c[0],a.c[0]+1,"original dt1fs");
  long double oldsum=0,halfsum=0;
  for(size_t i=0;i<a.mol.size();++i) {
    const auto &m=a.mol[i];long double half[3];
    for(int k=0;k<3;++k){half[k]=m.v[k]+.5L*(m.f[k]*8.314471183073395e-7L/m.mass-a.c[1]*(long double)m.v[k]);
      oldsum+=m.mass*(long double)m.v[k]*m.v[k];halfsum+=m.mass*half[k]*half[k];}
  }
  long double reduced=1.660539040427164e-27L*1e10L/1.3806504e-23L;
  long double multiplier=a.c[1]+.5L/a.c[2]*(.5L*reduced*oldsum-.5L*a.c[3]*298)+
    .5L/a.c[2]*(.5L*reduced*halfsum-.5L*a.c[3]*298);
  near(b.c[1],multiplier,"whole-state two Nose-Hoover multiplier stages");
  for(size_t i=0;i<a.mol.size();++i) {
    const auto &m=a.mol[i];const auto &n=b.mol[i];
    need(m.id==n.id&&m.atoms.size()==n.atoms.size(),"all molecular identities retained");
    long double com[3]={},shift[3]={},delta[3],half[3];
    std::vector<long double> pos(m.atoms.size()*3);
    for(int k=0;k<3;++k){delta[k]=m.w[k]+.5L*m.acc[k];
      near(n.angle[k],m.angle[k]+delta[k],"full angular position stage");
      near(n.acc[k],m.torque[k]/m.inertia,"full angular acceleration stage");
      near(n.oldacc[k],m.acc[k],"full angular acceleration recovery");
      near(n.w[k],m.w[k]+.5L*(m.torque[k]/m.inertia+m.acc[k]),"full angular velocity stage");
      half[k]=m.v[k]+.5L*(m.f[k]*8.314471183073395e-7L/m.mass-a.c[1]*(long double)m.v[k]);
      near(n.ov[k],m.v[k],"all saved translational velocities");
      near(n.v[k],(half[k]+.5L*n.f[k]*8.314471183073395e-7L/m.mass)/(1+.5L*b.c[1]),"all final NH velocities");}
    for(size_t j=0;j<m.atoms.size();++j) {
      long double *v=&pos[3*j];
      for(int k=0;k<3;++k) v[k]=m.atoms[j].x[k]-m.com[k]+m.v[k]+
        .5L*(m.f[k]*8.314471183073395e-7L/m.mass-a.c[1]*(long double)m.v[k]);
      // Source rotates around stored PREVIOUS COM after translation. Preserve
      // this source convention, rather than substituting generic rigid physics.
      for(int axis=0;axis<3;++axis)rotate(v,axis,delta[axis]);
      for(int k=0;k<3;++k){v[k]+=m.com[k];com[k]+=m.atoms[j].p[0]*v[k];}
    }
    for(int k=0;k<3;++k){com[k]/=m.mass;shift[k]=com[k]>25?-50:(com[k]< -25?50:0);
      near(n.diff[k],m.diff[k]-shift[k],"full PBC diffusion correction");}
    for(size_t j=0;j<m.atoms.size();++j)for(int k=0;k<3;++k)
      near(n.atoms[j].x[k],pos[3*j+k]+shift[k],"all original translated/rotated/wrapped atom coordinates");
  }
}
int main(int argc,char **argv) {
  if(argc!=2){fprintf(stderr,"Usage: %s full-source.trace\n",argv[0]);return 2;}
  FILE *f=fopen(argv[1],"r");if(!f){perror(argv[1]);return 2;}
  State previous,current;need(read_state(f,previous),"initial state exists");
  need(previous.step==0,"initial step0");physical_state(previous);initial_rng(previous);
  int states=1;
  while(read_state(f,current)){physical_state(current);transition(previous,current);previous=current;++states;}
  fclose(f);need(states==11&&previous.step==10,"full original inclusive 0..10 MD lifecycle");
  printf("PASS %llu full-state checks, %llu finite scalars, %d states, 3371 atoms/955 molecules; independent max scaled error %.12Le <= 1e-3\n",checks,scalars,states,worst);
}
