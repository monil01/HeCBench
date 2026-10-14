// Diagnostic executable only; no reference is linked into production main.
#define main mcmd_diagnostic_driver
#include "main.cpp"
#undef main
#include <cstring>
#include <cstdint>
#include <limits>

void source_force_kernel(int,int,int,double,double,int,int,double,
                         const double*,const double*,d_atom*);
static unsigned long long checks=0;
static long double max_scaled=0;
static void require(bool ok,const char *what) {
  ++checks; if(!ok) { fprintf(stderr,"FAIL check %llu: %s\n",checks,what); exit(1); }
}
static void close_math(double got,long double expected,const char *what) {
  long double e=fabsl(got-expected)/fmaxl(1,fabsl(expected));
  if(e>max_scaled) max_scaled=e;
  require(std::isfinite(got)&&std::isfinite(expected)&&e<=1e-3L,what);
}
static const double box[9]={50,0,0,0,50,0,0,0,50};
static const double reciprocal[9]={.02,0,0,0,.02,0,0,0,.02};
static void run(std::vector<d_atom> &a,int form,int ks=1,int km=3,double cutoff=12) {
  force_kernel(int(a.size()),256,form,cutoff,.14,km,ks,2.1304,box,reciprocal,a.data());
}

// Independent scalar long-double pair ENERGY, not the production force body.
// Full signed reciprocal sphere rather than source's half-sphere/component loops.
static long double pair_energy(const d_atom &a,const d_atom &b,int form,int ks) {
  if(a.molid==b.molid) return 0;
  long double d[3],r2=0;
  for(int k=0;k<3;++k) { d[k]=(long double)a.pos[k]-b.pos[k];
    d[k]-=50*nearbyintl(d[k]/50); r2+=d[k]*d[k]; }
  long double r=sqrtl(r2),e=0,pi=acosl(-1.L),alpha=.14L;
  if(!(a.frozen&&b.frozen)) {
    long double sig=((long double)a.sig+b.sig)/2;
    long double eps=sqrtl((long double)a.eps*b.eps);
    if(r<=12 && sig && eps) {
      long double t=powl(sig/r,6); e+=4*eps*(t*t-t);
    }
    if(form>=1 && a.charge && b.charge) {
      long double q=(long double)a.charge*b.charge;
      if(r<=12) e+=q*erfcl(alpha*r)/r;
      if(ks) for(int x=-3;x<=3;++x) for(int y=-3;y<=3;++y) for(int z=-3;z<=3;++z) {
        int l2=x*x+y*y+z*z; if(!l2||l2>9) continue;
        long double k[3]={2*pi*x/50,2*pi*y/50,2*pi*z/50};
        long double k2=k[0]*k[0]+k[1]*k[1]+k[2]*k[2];
        e+=4*pi/125000*q*expl(-k2/(4*alpha*alpha))*
            cosl(k[0]*d[0]+k[1]*d[1]+k[2]*d[2])/k2;
      }
    }
  }
  if(form==2 && r<=12) {
    long double id=0,jd=0,ij=0;
    for(int n=0;n<3;++n) { id+=(long double)a.u[n]*d[n];
      jd+=(long double)b.u[n]*d[n]; ij+=(long double)a.u[n]*b.u[n]; }
    long double damp=2.1304L,t=damp*r;
    if(a.polar && b.charge) e-=b.charge*id*(1/(r*r*r)-1/(144*r));
    if(b.polar && a.charge) e+=a.charge*jd*(1/(r*r*r)-1/(144*r));
    if(a.polar && b.polar) {
      e+=ij/powl(r,3)*(1-expl(-t)*(1+t+t*t/2))-
          3*id*jd/powl(r,5)*(1-expl(-t)*(1+t+t*t/2+t*t*t/6));
    }
  }
  return e;
}
static void force_tests() {
  const int lengths[]={0,1,2,3,31,63,64,65,257};
  for(int N:lengths) for(int form=0;form<3;++form) for(int ks=0;ks<2;++ks) {
    std::vector<d_atom> a(N);
    for(int i=0;i<N;++i) {
      a[i].molid=i/2; a[i].frozen=(i%5==0);
      a[i].eps=(i%7==0)?0:12+i%9; a[i].sig=1.3+.03*(i%4);
      a[i].charge=(i%6==0)?0:.4*(i%3-1);
      a[i].polar=(i%4==0)?0:.7;
      for(int n=0;n<3;++n) { a[i].pos[n]=((i*(17+n*8))%71)*.61+n*.23+.001*i*(n+1);
        a[i].u[n]=.02*((i+n)%5-2); a[i].f[n]=.01*(n-i); }
    }
    auto b=a; run(a,form,ks);
    source_force_kernel(N,256,form,12,.14,3,ks,2.1304,box,reciprocal,b.data());
    for(int i=0;i<N;++i) for(int n=0;n<3;++n)
      require(std::isfinite(a[i].f[n]) && memcmp(&a[i].f[n],&b[i].f[n],sizeof(double))==0,
              "actual OMP CPU body exact force (all lanes/tails/forms)");
  }
  for(int form=0;form<3;++form) for(int ks=0;ks<2;++ks)
    for(int f=0;f<4;++f) for(int variant=0;variant<5;++variant) {
      std::vector<d_atom> a(2);
      a[0].molid=0; a[1].molid=variant==4?0:1;
      for(int j=0;j<2;++j) {
        a[j].eps=variant==1?0:17+8*j; a[j].sig=1.7+.3*j;
        a[j].charge=(variant==2&&j==0)?0:(j?.8:-.6);
        a[j].polar=(variant==3&&j==1)?0:.9;
        a[j].frozen=bool(f&(1<<j));
        for(int n=0;n<3;++n) a[j].u[n]=.05*(n+1)*(j?-.4:.7);
      }
      a[0].pos[0]=24; a[0].pos[1]=1; a[0].pos[2]=.7;
      a[1].pos[0]=-22; a[1].pos[1]=-1; a[1].pos[2]=.2;
      auto out=a; run(out,form,ks);
      for(int j=0;j<2;++j) for(int n=0;n<3;++n) {
        auto plus=a,minus=a; const double h=1e-4;
        plus[j].pos[n]+=h; minus[j].pos[n]-=h;
        long double ep=pair_energy(plus[0],plus[1],form,ks);
        long double em=pair_energy(minus[0],minus[1],form,ks);
        close_math(out[j].f[n],-(ep-em)/(2*h),"independent energy finite-difference force");
        close_math(out[0].f[n]+out[1].f[n],0,"Newton pair antisymmetry");
      }
    }
  // Known LJ sigma point, minimum and exact cutoff inclusion/exclusion.
  for(double r:{2.,2.*pow(2.,1./6.),12.,std::nextafter(12.,13.),24.}) {
    std::vector<d_atom>a(2);a[0].molid=0;a[1].molid=1;
    for(auto &v:a){v.eps=3;v.sig=2;}
    a[0].pos[0]=r;run(a,0,0);
    long double expected=r<=12?72.L/r*(2*powl(2.L/r,12)-powl(2.L/r,6)):0;
    close_math(a[0].f[0],expected,"known LJ/cutoff geometry");
    require(a[0].f[1]==0&&a[0].f[2]==0,"axis transverse zero");
  }
  // Source singularity remains nonfinite: do not silently clamp overlapping sites.
  std::vector<d_atom>a(2);a[0].molid=0;a[1].molid=1;
  a[0].eps=a[1].eps=1;a[0].sig=a[1].sig=1;run(a,0,0);
  require(!std::isfinite(a[0].f[0]),"source zero-separation singularity retained");
}
static void rng_acceptance_tests() {
  uint64_t state=(uint64_t(123)<<16)|0x330e;
  srand48(123);
  for(int i=0;i<10000;++i) {
    state=(state*UINT64_C(0x5deece66d)+11)&UINT64_C(0xffffffffffff);
    require(getrand()==ldexp(double(state),-48),"independent 48-bit LCG exact sequence");
  }
  System s;s.constants.temp=298;s.constants.pres=1.2;s.constants.fugacity_single=1;
  Molecule p;p.fugacity=.8;s.proto.push_back(p);
  s.stats.count_movables=7;s.pbc.volume=1000;s.pbc.old_volume=950;
  s.constants.total_energy=1000;
  for(int ensemble:{ENSEMBLE_NVT,ENSEMBLE_NPT,ENSEMBLE_UVT,ENSEMBLE_NVE})
    for(double delta:{-100000.,-30.,0.,70.,500.}) {
      s.constants.ensemble=ensemble;
      for(int move:{MOVETYPE_DISPLACE,MOVETYPE_INSERT,MOVETYPE_REMOVE,MOVETYPE_VOLUME}) {
        if(move!=MOVETYPE_DISPLACE && !(ensemble==ENSEMBLE_UVT&&(move==MOVETYPE_INSERT||move==MOVETYPE_REMOVE)) &&
           !(ensemble==ENSEMBLE_NPT&&move==MOVETYPE_VOLUME)) continue;
        long double v=expl(-(long double)delta/298);
        if(ensemble==ENSEMBLE_NVE) v=powl((1000-10-delta)/(1000-10.L),10.5L);
        if(move==MOVETYPE_INSERT) v*=1000*.8L*s.constants.ATM2REDUCED/(298*7);
        if(move==MOVETYPE_REMOVE) v*=298*8/(1000*.8L*s.constants.ATM2REDUCED);
        if(move==MOVETYPE_VOLUME) v=expl(-(delta+1.2L*s.constants.ATM2REDUCED*50-8*298*logl(1000/950.L))/298);
        close_math(get_boltzmann_factor(s,10,10+delta,move),fminl(v,1e4L),"independent ensemble acceptance ratio");
      }
    }
  System mc;mc.constants.ensemble=ENSEMBLE_NVT;mc.constants.temp=298;
  mc.constants.potential_form=POTENTIAL_LJ;mc.constants.rd_lrc=0;
  mc.constants.rotate_option=0;mc.constants.displace_factor=0;
  mc.constants.all_pbc=0;mc.constants.mc_pbc=0;mc.constants.mode="mc";
  Molecule m;m.name="fixture";m.frozen=0;m.mass=1;
  Atom a;a.mass=1;a.frozen=0;m.atoms.push_back(a);mc.molecules.push_back(m);
  mc.proto.push_back(m);mc.stats.count_movables=1;mc.stats.movids.push_back(0);
  srand48(123);runMonteCarloStep(mc);
  require(mc.stats.MCmoveAccepted&&mc.stats.displace_accepts==1,"actual MC zero-energy acceptance");
  state=(uint64_t(123)<<16)|0x330e;
  for(int i=0;i<6;++i) state=(state*UINT64_C(0x5deece66d)+11)&UINT64_C(0xffffffffffff);
  require(getrand()==ldexp(double(state),-48),"MC consumes original five random draws");
  mc.constants.iter_success=1;runMonteCarloStep(mc);
  require(!mc.stats.MCmoveAccepted&&mc.stats.displace_accepts==1,"actual MC iterative-failure rejection");
}
static void integration_tests() {
  for(double dt:{.1,1.,2.}) for(double lm:{-.01,0.,.03}) {
    Atom a;a.mass=12;
    for(int n=0;n<3;++n){a.pos[n]=n+.2;a.vel[n]=.01*(n-1);a.force[n]=10*(n+1);}
    Atom old=a;a.calc_pos_VV_NH(dt,lm);
    for(int n=0;n<3;++n) close_math(a.pos[n],old.pos[n]+(long double)dt*old.vel[n]+
      .5L*dt*dt*((long double)old.force[n]*KA2AFS2/12-lm*(long double)old.vel[n]),"NH position equation");
    a=old;a.calc_vel_verlet(dt,1,lm);
    for(int n=0;n<3;++n){close_math(a.vel[n],old.vel[n]+.5L*dt*(old.force[n]*(long double)KA2AFS2/12-lm*(long double)old.vel[n]),"NH first velocity phase");
      require(a.ov[n]==old.vel[n],"NH saved velocity");}
    Atom half=a;a.calc_vel_VV_NH_final(dt,lm);
    for(int n=0;n<3;++n)close_math(a.vel[n],(half.vel[n]+.5L*dt*half.force[n]*KA2AFS2/12)/(1+.5L*dt*lm),"NH final velocity equation");
  }
  System s;Molecule m;m.mass=3;m.frozen=0;m.dof=6;
  for(int j=0;j<2;++j){Atom a;a.frozen=0;a.mass=j+1;a.pos[0]=2*j;
    a.force[1]=j?4:-2;m.atoms.push_back(a);}
  m.calc_center_of_mass();close_math(m.com[0],4/3.L,"mass-weighted COM");
  m.calc_force();close_math(m.force[1],2,"molecular force reduction");
  m.calc_torque();close_math(m.torque[2],16/3.L,"cross-product torque");
  m.calc_inertia();close_math(m.inertia,8/3.L*AMU2KG/1.3806488e-23L*1e10L,"source scalar inertia units");
  m.vel[0]=.002;m.ov[0]=.003;s.molecules.push_back(m);
  s.constants.md_mode=MD_MOLECULAR;s.constants.ensemble=ENSEMBLE_NVT;
  s.constants.temp=298;s.constants.md_dt=1;s.constants.thermostat_type=THERMOSTAT_NOSEHOOVER;
  close_math(calcDOF(s),7,"NH extra degree of freedom");calculateNH_Q(s);
  close_math(s.constants.NH_Q,7*298*400.L,"NH thermostat mass");
  long double expected=0;
  for(int phase=0;phase<2;++phase) {long double v=phase?.002L:.003L;
    expected+=.5L/s.constants.NH_Q*(.5L*3*v*v*s.constants.reduced2K-.5L*7*298);
    updateLM(s,phase);close_math(s.constants.lagrange_multiplier,expected,"NH both multiplier half steps");}
  for(int axis=0;axis<3;++axis) {double *r=rotatePointRadians(s,1,2,3,axis,.7);
    close_math((long double)r[0]*r[0]+(long double)r[1]*r[1]+(long double)r[2]*r[2],14,"rotation norm invariant");}
}
static void setup_and_optional_tests() {
  System s;s.constants.md_mode=MD_MOLECULAR;s.constants.temp=298;
  s.constants.thermostat_type=THERMOSTAT_NOSEHOOVER;s.stats.count_movables=3;
  Molecule p;p.name="fixture";p.mass=18;p.dof=6;p.frozen=0;
  s.proto.push_back(p);
  for(int i=0;i<3;++i) {Molecule m=p;Atom a;a.mass=18;a.frozen=0;
    m.atoms.push_back(a);s.molecules.push_back(m);}
  srand48(123);initialVelMD(s,1);
  uint64_t state=(uint64_t(123)<<16)|0x330e;
  long double amplitude=1e-5L*sqrtl(s.constants.kb*298.L*6/(18*s.constants.amu2kg))/sqrtl(3.L);
  for(int i=0;i<3;++i)for(int n=0;n<3;++n) {
    state=(state*UINT64_C(0x5deece66d)+11)&UINT64_C(0xffffffffffff);
    close_math(s.molecules[i].vel[n],state>(UINT64_C(1)<<47)?amplitude:-amplitude,
               "independent initial thermal amplitude and RNG sign/order");
    require(s.molecules[i].original_vel[n]==s.molecules[i].vel[n],"saved initial velocity");
  }
  s.pbc.alpha=s.pbc.beta=s.pbc.gamma=90;
  s.pbc.a=s.pbc.b=s.pbc.c=50;
  s.pbc.x_length=s.pbc.y_length=s.pbc.z_length=50;
  for(int r=0;r<3;++r)for(int c=0;c<3;++c)s.pbc.basis[r][c]=(r==c?50:0);
  setupBox(s);close_math(s.pbc.volume,125000,"box determinant");
  for(int axis=0;axis<3;++axis) for(double x:{-80.,-25.1,-25.,25.,25.1,80.}) {
    for(int n=0;n<3;++n)s.molecules[0].atoms[0].pos[n]=0;
    s.molecules[0].atoms[0].pos[axis]=x;
    checkInTheBox(s,0);
    close_math(s.molecules[0].com[axis],x>25?x-50:(x< -25?x+50:x),"source one-box boundary shift including exact faces");
  }
  // Two sites: analytic solution of (alpha^-1 I + offdiag) mu = E.
  // Zero offdiag is a known diagonal linear system; source must still do all 4
  // requested iterations, including ranking and PALMO, not terminate early.
  System pol;pol.constants.total_atoms=2;
  for(int i=0;i<2;++i){Molecule m;m.frozen=0;Atom a;a.frozen=0;a.polar=i?0:.8;
    for(int n=0;n<3;++n)a.efield[n]=.1*(n+1);
    a.pos[0]=3*i;m.atoms.push_back(a);pol.molecules.push_back(m);}
  pol.constants.all_pbc=0;makeAtomMap(pol);
  pol.constants.A_matrix_full=(double**)calloc(6,sizeof(double*));
  for(int i=0;i<6;++i)pol.constants.A_matrix_full[i]=(double*)calloc(6,sizeof(double));
  require(thole_iterative(pol)==4,"original full fixed dipole iteration count");
  for(int i=0;i<2;++i)for(int n=0;n<3;++n)
    close_math(pol.molecules[i].atoms[0].dip[n],i?0:.8L*.1L*(n+1),"independent diagonal induced dipoles including zero polarizability");
  for(int i=0;i<6;++i)free(pol.constants.A_matrix_full[i]);free(pol.constants.A_matrix_full);
  // Source CPU LJ/Ewald helper path, distinct pair accumulation from device body.
  System cpu;cpu.constants.ensemble=ENSEMBLE_NVT;cpu.constants.ewald_alpha=.14;
  cpu.constants.ewald_kmax=3;cpu.constants.ewald_num_k=61;cpu.constants.calc_pressure_option=0;
  cpu.pbc=s.pbc;cpu.pbc.cutoff=12;cpu.constants.potential_form=POTENTIAL_LJES;
  std::vector<d_atom> atoms(7);
  for(int i=0;i<7;++i) {Molecule m;m.mass=1;m.frozen=0;
    Atom a;a.mass=1;a.frozen=0;a.eps=12+i;a.sig=1.8;a.C=(i%2?-.7:.6);
    for(int n=0;n<3;++n)a.pos[n]=.7*i*(n+1)+.2*(i%3);
    m.atoms.push_back(a);cpu.molecules.push_back(m);
    atoms[i].molid=i;atoms[i].eps=a.eps;atoms[i].sig=a.sig;atoms[i].charge=a.C;
    for(int n=0;n<3;++n)atoms[i].pos[n]=a.pos[n];}
  lj_force(cpu);coulombic_real_force(cpu);run(atoms,1);
  for(int i=0;i<7;++i)for(int n=0;n<3;++n)
    close_math(atoms[i].f[n],cpu.molecules[i].atoms[0].force[n],"actual original CPU pair LJ/Ewald helper force");
}
int main() {
  force_tests();rng_acceptance_tests();integration_tests();setup_and_optional_tests();
  printf("PASS %llu independent/source checks; max mathematical scaled error %.12Le (limit 1e-3)\n",checks,max_scaled);
}
