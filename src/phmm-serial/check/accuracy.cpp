// MIT; source arithmetic control derived from phmm-omp/kernel.h and
// phmm-cuda/kernel.h. The separate wide operator below is NOT that control.
#include "kernel.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <algorithm>

struct Frame {
  uint32_t header[10];
  fArray a[x_dim+1],b[x_dim+1],e[x_dim+1];
  tArray t[x_dim+1]; lArray l[2]; sArray s[batch];
};
static unsigned long long source_calls=0;
static long double worst=0;
static void require(bool ok,const char *why) {
  if(!ok){std::fprintf(stderr,"FAIL: %s\n",why);std::exit(1);}
}

// Literal source double operation order; no production routine is called.
// Shared arrays are published before consumer loops, as in CUDA barriers.
static void source_cell(int i,int j,const fArray *in,fArray *out,const Frame &p) {
  ++source_calls;
  for(int b=0;b<batch;++b) {
    double e[batch][2]={},f01[2],part[4][2];
    for(int s=0;s<2;++s)e[b][s]=p.e[i][j][b][s];
    if(j==0) {
      if(i==1) {
        for(int s=0;s<2;++s)out[i][0][b][s]=p.s[b][s]*e[0][s];
      } else {
        for(int s=0;s<2;++s)f01[s]=in[i-1][0][b][s];
        for(int s=0;s<2;++s) {
          double v=0;
          for(int k=0;k<2;++k)v+=f01[k]*p.t[i-1][b][k][s];
          v*=e[b][s]*p.l[0][1][b][s];part[0][s]=v;
        }
        for(int s=0;s<2;++s)out[i][0][b][s]=part[0][s];
      }
    } else {
      for(int s=0;s<2;++s) {
        double s0=0,s1=0,s2=0,s3=0;
        for(int k=0;k<2;++k) {
          s0+=in[i-1][j-1][b][k]*p.t[i-1][b][k][s];
          s1+=in[i-1][j][b][k]*p.t[i-1][b][k][s];
          s2+=in[i][j-1][b][k]*p.t[i][b][k][s];
          s3+=in[i][j][b][k]*p.t[i][b][k][s];
        }
        s0*=p.l[0][0][b][s];s1*=p.l[0][1][b][s];
        s2*=p.l[1][0][b][s];s3*=p.l[1][1][b][s];
        part[0][s]=s0;part[1][s]=s1;part[2][s]=s2;part[3][s]=s3;
      }
      for(int lane=0;lane<2;++lane)for(int s=0;s<2;++s) {
        double v=part[0][s]+part[1][s]+part[2][s]+part[3][s];
        v*=e[b][s];out[i][j][b][s]=v;
      }
    }
  }
}

// Independent prescribed linear map: eight weighted source coordinates per
// output coordinate. No thread-private/shared arrays or production arithmetic.
// Coefficients are multiplied first in extended precision, then matrix-vector
// action is accumulated. This is not a normalized probability recurrence.
struct Wide {long double a[3936],b[3936];};
static int at(int i,int j,int b,int s){return ((i*41+j)*4+b)*2+s;}
static void operator_cell(int i,int j,const long double *in,long double *out,
                          const Frame &p) {
  for(int b=0;b<4;++b)for(int s=0;s<2;++s) {
    long double v=0;
    if(j==0 && i==1) {
      v=b==0?(long double)p.s[b][s]*p.e[1][0][0][s]:0;
    } else {
      for(int r=0;r<2;++r)for(int c=0;c<2;++c) {
        if(j==0 && (r!=0 || c!=1))continue;
        const int row=i-1+r,col=j==0?0:j-1+c;
        for(int k=0;k<2;++k) {
          long double coefficient=(long double)p.e[i][j][b][s]*
              p.l[r][c][b][s]*p.t[row][b][k][s];
          v+=coefficient*in[at(row,col,b,k)];
        }
      }
    }
    out[at(i,j,b,s)]=v;
  }
}
static void wide_init(Wide &w,const Frame &p) {
  for(int z=0;z<3936;++z){w.a[z]=((const double*)p.a)[z];w.b[z]=((const double*)p.b)[z];}
}
static void compare_wide(const Frame &p,const Wide &w) {
  for(int z=0;z<7872;++z) {
    double value=z<3936?((const double*)p.a)[z]:((const double*)p.b)[z-3936];
    long double expected=z<3936?w.a[z]:w.b[z-3936];
    require(std::isfinite(value)&&std::isfinite(expected),"finite full A/B");
    long double err=std::fabs(value-expected)/std::max(1.0L,std::fabs(expected));
    worst=std::max(worst,err);
    require(err<=1e-12L,"independent linear operator accuracy (stricter than runbook 1e-3)");
  }
}
static void compare_ab(const Frame &a,const Frame &b) {
  require(std::memcmp(a.a,b.a,sizeof(a.a))==0,"source A bit-exact");
  require(std::memcmp(a.b,b.b,sizeof(a.b))==0,"source B bit-exact");
}

// Independent minstd_rand0/canonical mapper, not std::random machinery.
struct InputRng {
  uint64_t value=123;unsigned raw=0,uniform=0;
  uint64_t next(){++raw;value=(value*16807)%2147483647;return value;}
  double draw() {
    ++uniform;double sum=0,weight=1;
    for(int k=0;k<2;++k){sum+=(double)(next()-1)*weight;weight*=2147483646.0L;}
    double v=sum/weight;return v>=1?std::nextafter(1.0,0.0):v;
  }
};
static void input(Frame &p) {
  std::memset(&p,0,sizeof p);InputRng rng;
  for(int z=0;z<3936;++z){((double*)p.a)[z]=rng.draw();((double*)p.e)[z]=rng.draw();}
  for(int z=0;z<288;++z)((double*)p.t)[z]=rng.draw();
  for(int z=0;z<8;++z)((double*)p.s)[z]=rng.draw();
  for(int z=0;z<32;++z)((double*)p.l)[z]=rng.draw();
  require(rng.uniform==8200 && rng.raw==16400,"RNG draw count");
}
static void production_cell(int i,int j,Frame &p,fArray *in,fArray *out) {
  pair_HMM_forward(4,2,i,j,in,p.t,p.e,p.l,p.s,out);
}
static void fixtures() {
  Frame p,control;input(p);control=p;Wide wide;wide_init(wide,p);
  fArray *cur=p.a,*next=p.b,*cc=control.a,*cn=control.b;
  long double *wc=wide.a,*wn=wide.b;
  for(int sweep=0;sweep<2;++sweep)for(int i=1;i<=11;++i)for(int j=1;j<=40;++j) {
    production_cell(i,j,p,cur,next);source_cell(i,j,cc,cn,control);
    operator_cell(i,j,wc,wn,control);
    compare_ab(p,control);compare_wide(p,wide);
    std::swap(cur,next);std::swap(cc,cn);std::swap(wc,wn);
  }
  Frame fixed=p;
  for(int i=1;i<=11;++i)for(int j=1;j<=40;++j){production_cell(i,j,p,cur,next);std::swap(cur,next);}
  compare_ab(p,fixed);
  // Known single-edge paths: identity state transition, only the left
  // neighbor enabled. Each computed cell must equal its row's A boundary.
  std::memset(&p,0,sizeof p);
  for(int z=0;z<3936;++z)((double*)p.e)[z]=1;
  for(int i=0;i<=11;++i)for(int b=0;b<4;++b)for(int s=0;s<2;++s) {
    p.t[i][b][s][s]=1;p.l[1][0][b][s]=1;
    p.a[i][0][b][s]=2+i+b+s;
  }
  cur=p.a;next=p.b;
  for(int i=1;i<=11;++i)for(int j=1;j<=40;++j) {
    production_cell(i,j,p,cur,next);
    for(int b=0;b<4;++b)for(int s=0;s<2;++s)
      require(next[i][j][b][s]==2+i+b+s,"known identity left-edge path");
    std::swap(cur,next);
  }
  // Exhaustive basis of the 4-neighbor x 2-source-state map for all teams.
  // Dyadic coefficients give exact independently calculable weights.
  std::memset(&p,0,sizeof p);
  for(int z=0;z<3936;++z)((double*)p.e)[z]=0.5;
  for(int z=0;z<288;++z)((double*)p.t)[z]=(z%7+1)*0.125;
  for(int z=0;z<32;++z)((double*)p.l)[z]=(z%5+1)*0.125;
  for(int b=0;b<4;++b)for(int r=0;r<2;++r)for(int c=0;c<2;++c)for(int k=0;k<2;++k) {
    std::memset(p.a,0,sizeof p.a);std::memset(p.b,0,sizeof p.b);
    p.a[1+r][2+c][b][k]=1;production_cell(2,3,p,p.a,p.b);
    for(int bb=0;bb<4;++bb)for(int s=0;s<2;++s) {
      double want=bb==b?0.5*p.l[r][c][b][s]*p.t[1+r][b][k][s]:0;
      require(p.b[2][3][bb][s]==want,"basis/team/state/neighbor coefficient");
    }
  }
  // Known all-ones map: 4 neighbors, 2 states -> exactly 8, no normalization.
  for(int z=0;z<3936;++z){((double*)p.a)[z]=1;((double*)p.e)[z]=1;}
  for(int z=0;z<288;++z)((double*)p.t)[z]=1;
  for(int z=0;z<32;++z)((double*)p.l)[z]=1;
  for(int z=0;z<8;++z)((double*)p.s)[z]=2;
  production_cell(11,40,p,p.a,p.b);
  for(int b=0;b<4;++b)for(int s=0;s<2;++s)require(p.b[11][40][b][s]==8,"known eight-term action");
  // Explicit unused first-column policy: e[0] is zero in teams 1..3.
  production_cell(1,0,p,p.a,p.b);
  for(int b=0;b<4;++b)for(int s=0;s<2;++s)require(p.b[1][0][b][s]==(b==0?2:0),"j0 base undefined-row policy");
  production_cell(11,0,p,p.a,p.b);
  for(int b=0;b<4;++b)for(int s=0;s<2;++s)require(p.b[11][0][b][s]==2,"j0 two-state transition");
  // Zero operator and no out-of-cell writes, including edges.
  std::memset(p.e,0,sizeof p.e);std::memset(p.b,0,sizeof p.b);
  production_cell(1,1,p,p.a,p.b);
  for(double v:((double (&)[3936])p.b))require(v==0,"zero map and write bounds");
  std::printf("{\"fixtures\":\"PASS\",\"prefix_full_AB_comparisons\":880,\"basis_inputs\":32,\"rng_uniform\":8200,\"rng_raw\":16400,\"max_scaled_error\":%.18Lg}\n",worst);
}
static void read_frame(const char *dir,unsigned phase,unsigned repeat,Frame &p) {
  char path[4096];require(std::snprintf(path,sizeof path,"%s/state-%u.bin",dir,phase)<(int)sizeof path,"path");
  FILE *f=std::fopen(path,"rb");require(f,"open state");
  require(std::fread(p.header,sizeof p.header,1,f)==1,"state header");
  uint32_t expected[10]={0x50484d31,1,phase,repeat,11,40,4,3,8,0};
  require(std::memcmp(expected,p.header,sizeof expected)==0,"state schema/shape/repetitions/current buffer");
  void *ptr[6]={p.a,p.b,p.e,p.t,p.l,p.s};
  size_t size[6]={sizeof p.a,sizeof p.b,sizeof p.e,sizeof p.t,sizeof p.l,sizeof p.s};
  for(int z=0;z<6;++z)require(std::fread(ptr[z],1,size[z],f)==size[z],"state payload");
  require(std::fgetc(f)==EOF && !std::ferror(f),"state exact byte count 97128");
  require(std::fclose(f)==0,"state close");
}
int main(int argc,char **argv) {
  if(argc==2 && std::strcmp(argv[1],"--fixtures")==0){fixtures();return 0;}
  if(argc==3 && std::strcmp(argv[1],"--guard")==0) {
    Frame p;input(p);int n=std::atoi(argv[2]);
    pair_HMM_forward(n==0?3:4,n==1?1:2,n==2?0:n==3?12:1,n==4?-1:n==5?41:1,
                     n==6?nullptr:p.a,n==8?nullptr:p.t,n==9?nullptr:p.e,
                     n==10?nullptr:p.l,n==11?nullptr:p.s,n==12?nullptr:n==7?p.a:p.b);
    return 2; // A missed guard must never masquerade as an expected exit 1.
  }
  if(argc!=3){std::fprintf(stderr,"usage: accuracy --fixtures | state-dir repeat\n");return 2;}
  const unsigned repeat=std::strtoul(argv[2],nullptr,10);require(repeat>0,"repeat");
  Frame initial,actual,expected;read_frame(argv[1],0,repeat,initial);read_frame(argv[1],1,repeat,actual);input(expected);
  compare_ab(initial,expected);
  require(std::memcmp(initial.e,expected.e,sizeof initial.e)==0,"all RNG emissions bit exact");
  require(std::memcmp(initial.t,expected.t,sizeof initial.t)==0,"all RNG transitions bit exact");
  require(std::memcmp(initial.l,expected.l,sizeof initial.l)==0,"all RNG likelihood bit exact");
  require(std::memcmp(initial.s,expected.s,sizeof initial.s)==0,"all RNG start bit exact");
  require(std::memcmp(initial.e,actual.e,sizeof initial.e)==0 && std::memcmp(initial.t,actual.t,sizeof initial.t)==0 &&
          std::memcmp(initial.l,actual.l,sizeof initial.l)==0 && std::memcmp(initial.s,actual.s,sizeof initial.s)==0,"read-only coefficient arrays");
  Wide wide;wide_init(wide,initial);long double *wc=wide.a,*wn=wide.b;
  for(int i=1;i<=11;++i)for(int j=1;j<=40;++j){operator_cell(i,j,wc,wn,initial);std::swap(wc,wn);}
  fArray *cur=expected.a,*next=expected.b;
  for(unsigned rep=0;rep<repeat;++rep) {
    for(int i=1;i<=11;++i)for(int j=1;j<=40;++j){source_cell(i,j,cur,next,expected);std::swap(cur,next);}
    compare_wide(expected,wide); // all physical source repetitions, not a cached source control
  }
  require(source_calls==440ULL*repeat,"physical source call count");
  compare_ab(actual,expected);compare_wide(actual,wide);
  double checksum=0;for(int z=0;z<3936;++z)checksum+=((double*)actual.a)[z];
  std::printf("{\"validation\":\"PASS\",\"repetitions\":%u,\"source_cell_calls\":%llu,\"full_AB_values\":7872,\"immutable_values\":4264,\"rng_uniform\":8200,\"rng_raw\":16400,\"max_scaled_error\":%.18Lg,\"checksum_original_A\":%.17g}\n",repeat,source_calls,worst,checksum);
}
