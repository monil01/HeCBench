// Untimed tests: original CPU reference AND an independent dense-matrix oracle.
// No oracle routine is reachable from the production Wallace kernel.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include "constants.h"
#include "wallace_kernel.h"
#include "reference.h"
#include "rand_helpers.h"

static uint64_t checks=0;
static long double worst=0;
static void require(bool ok,const char *what) {
  ++checks;if(!ok){std::fprintf(stderr,"FAIL %s at check %llu\n",what,(unsigned long long)checks);std::exit(1);}
}
static void close_math(long double actual,long double expected,long double bound,const char *what) {
  long double e=fabsl(actual-expected);if(e>worst)worst=e;
  require(std::isfinite(actual)&&std::isfinite(expected)&&e<=bound,what);
}
static void exact(const float *a,const float *b,size_t n,const char *what) {
  for(size_t i=0;i<n;++i)require(std::isfinite(a[i])&&std::isfinite(b[i])&&std::memcmp(a+i,b+i,4)==0,what);
}
// Integer matrix = 2*Ha. Hb=-Ha. Derived directly from the orthogonal map,
// evaluated by dot products, not the source sum/subtraction sequence.
static const int matrix[4][4]={{1,-1,-1,-1},{-1,1,-1,-1},{1,1,-1,1},{1,1,1,-1}};
static unsigned address(unsigned seed,unsigned lane,unsigned channel) {
  uint64_t a=1,c=0;
  for(unsigned j=0;j<=channel;++j){a=a*241%256;c=(c*241+59)%256;}
  uint64_t outer=(uint64_t(1664525)*seed+1013904223)%4294967296ULL;
  return unsigned(((a*((outer+lane)%256)+c)%256)*8+channel);
}
static void matrix_step(const float *pre,const float *post,unsigned seed,unsigned blocks) {
  for(unsigned b=0;b<blocks;++b)for(unsigned l=0;l<256;++l)for(unsigned h=0;h<2;++h)
    for(unsigned r=0;r<4;++r){
      long double v=0;
      for(unsigned c=0;c<4;++c)v+=(h?-1:1)*matrix[r][c]*(long double)pre[b*2048+address(seed,l,h*4+c)]/2;
      close_math(post[b*2048+(h*4+r)*256+l],v,1e-3L,"dense orthogonal map");
    }
}
// Separate 64-bit modular arithmetic, never calls production Kiss/Rand/RandN.
struct IndependentNormal {
  uint64_t z=362436069,w=521288629,s=123456789,c=380116160,draws=0;
  bool cached=false;long double cn=0;
  uint32_t word(){
    const uint64_t mask=4294967295ULL;
    z=(36969*(z%65536)+z/65536)&mask;
    w=(18000*(w%65536)+w/65536)&mask;
    uint64_t m=(z*65536+w)&mask;
    s=(s^(s*131072&mask))&mask;s^=s/8192;s=(s^(s*32&mask))&mask;
    c=(69069*c+1234567)&mask;++draws;return uint32_t(((m^c)+s)&mask);
  }
  long double uniform(){uint64_t hi=word(),lo=word();return ldexpl((long double)(hi*4294967296ULL+lo),-64);}
  long double normal(){
    if(cached){cached=false;return cn;}
    long double radius=sqrtl(-2*logl(uniform())),angle=2*acosl(-1.L)*uniform();
    cn=sinl(angle)*radius;cached=true;return cosl(angle)*radius;
  }
};
static void fixtures() {
  for(unsigned r=0;r<4;++r)for(unsigned s=0;s<4;++s){
    int dot=0;for(unsigned c=0;c<4;++c)dot+=matrix[r][c]*matrix[s][c];
    require(dot==(r==s?4:0),"matrix orthogonality");
  }
  float a=1,b=2,c=3,d=4;Hadamard4x4a(a,b,c,d);
  require(a==-4&&b==-3&&c==2&&d==1,"known A signs");
  a=1;b=2;c=3;d=4;Hadamard4x4b(a,b,c,d);
  require(a==4&&b==3&&c==-2&&d==-1,"known B signs");
  const uint32_t words[8]={769445856U,742012328U,2121196314U,2805620942U,3214428071U,3762104941U,2038049824U,2598763430U};
  IndependentNormal bits;
  for(unsigned i=0;i<8;++i){require(bits.word()==words[i],"known KISS bitmath");require(Kiss()==words[i],"source KISS known words");}
  for(unsigned i=0;i<16384;++i)close_math(RandN(),bits.normal(),1e-3L,"source normal versus independent transcendental math");
  const long double c1=sqrtl(sqrtl(1-1.L/33554432)),c2=sqrtl(1-c1*c1);
  for(unsigned i=0;i<16384;++i)close_math(MakeChi2Scale(33554432),c1+c2*bits.normal(),1e-3L,"source radial scale versus math");
  require(wallace_kiss_z==bits.z&&wallace_kiss_w==bits.w&&wallace_kiss_jsr==bits.s&&wallace_kiss_jcong==bits.c&&wallace_normal_cached==bits.cached,"bounded host state and cache coverage");
  const unsigned seeds[5]={0,1,255,0xffffffffU,123456789};
  const unsigned sizes[3]={1,2,7};
  const unsigned known[8]={1848,1425,1642,451,1948,2037,718,39};
  for(unsigned j=0;j<8;++j)require(address(1,0,j)==known[j],"known gather indices");
  for(unsigned seed:seeds){
    bool seen[2048]={};
    for(unsigned l=0;l<256;++l)for(unsigned j=0;j<8;++j){unsigned k=address(seed,l,j);require(k<2048&&!seen[k],"gather bijection");seen[k]=true;}
    for(unsigned blocks:sizes){
      const size_t n=blocks*2048;
      std::vector<float> p(n),ref(n),out(n),ro(n),before(n),scales(blocks);
      for(unsigned b=0;b<blocks;++b)scales[b]=b%2?1.001f:0.999f;
      for(size_t i=0;i<n;++i)p[i]=float(int((i*37+13)%257)-128)/32.f;
      ref=p;
      for(unsigned iter=0;iter<31;++iter){
        before=p;rng_wallace(seed,p.data(),out.data(),scales.data(),blocks);
        reference(seed,ref.data(),ro.data(),scales.data(),blocks);
        exact(p.data(),ref.data(),n,"source pool");exact(out.data(),ro.data(),n,"source output");
        matrix_step(before.data(),p.data(),seed,blocks);
        for(size_t i=0;i<n;++i)require(out[i]==before[i]*scales[i/2048],"pre-transform scale/layout");
        for(unsigned b=0;b<blocks;++b){
          long double e0=0,e1=0;for(unsigned i=0;i<2048;++i){long double x=before[b*2048+i],y=p[b*2048+i];e0+=x*x;e1+=y*y;}
          close_math(e1,e0,1e-3L*fmaxl(1,e0),"pool energy");
        }
      }
      // Zero pool and unit impulses: all lanes, both four-dimensional blocks.
      std::fill(p.begin(),p.end(),0.f);p[0]=1;p[n-1]=-1;before=p;
      rng_wallace(seed,p.data(),out.data(),scales.data(),blocks);matrix_step(before.data(),p.data(),seed,blocks);
    }
  }
  std::puts("PASS bounded source/matrix/energy/bitmath/all-lane fixtures");
}
static void full_shape() {
  const size_t n=WALLACE_TOTAL_POOL_SIZE;
  std::vector<float> p(n),ref(n),pre(n),out(n),ro(n),scales(16384);
  for(size_t i=0;i<n;++i)p[i]=float(int((i*37+13)%257)-128)*0.0313f;
  for(unsigned i=0;i<16384;++i)scales[i]=i%2?1.001f:0.999f;
  pre=p;ref=p;
  rng_wallace(1,p.data(),out.data(),scales.data());
  reference(1,ref.data(),ro.data(),scales.data(),16384);
  exact(p.data(),ref.data(),n,"full-shape source pool");exact(out.data(),ro.data(),n,"full-shape source output");
  matrix_step(pre.data(),p.data(),1,16384);
  for(size_t i=0;i<n;++i)require(out[i]==pre[i]*scales[i/2048],"full-shape output layout");
  std::puts("PASS all 16384 blocks/256 lanes/33554432 FP32 values source and matrix");
}
struct Snapshot {
  uint64_t h[8];uint32_t host[5];double cn;
  std::vector<float> pool,scale,out,refpool,refout;
};
static void read_bytes(FILE *f,void *p,size_t n){require(fread(p,1,n,f)==n,"snapshot complete read");}
static void read_floats(FILE *f,std::vector<float>&v,size_t n){v.resize(n);read_bytes(f,v.data(),n*4);}
static Snapshot snapshot(const char *prefix,unsigned phase){
  char name[4096];snprintf(name,sizeof(name),"%s.%u.state",prefix,phase);
  FILE *f=fopen(name,"rb");require(f!=nullptr,"open snapshot");Snapshot s;
  read_bytes(f,s.h,64);read_bytes(f,s.host,20);read_bytes(f,&s.cn,8);
  require(s.h[0]==phase&&s.h[1]>=1&&s.h[2]==1&&s.h[3]==16384&&s.h[4]==256&&s.h[5]==33554432&&s.h[6]==33554432&&s.h[7]==16384,"source dimensions");
  read_floats(f,s.pool,33554432);read_floats(f,s.scale,16384);
  if(phase)read_floats(f,s.out,33554432);
  if(phase==1){read_floats(f,s.refpool,33554432);read_floats(f,s.refout,33554432);}
  require(fgetc(f)==EOF&&!ferror(f),"snapshot exact length");require(fclose(f)==0,"snapshot close");return s;
}
static void full(const char *prefix) {
  Snapshot initial=snapshot(prefix,0);
  IndependentNormal rng;long double sum=0,sum2=0,initial_error=0;
  for(float value:initial.pool){long double expected=rng.normal();initial_error=fmaxl(initial_error,fabsl(value-expected));close_math(value,expected,1e-3L,"independent Box-Muller initialization");sum+=value;sum2+=(long double)value*value;}
  long double c1=sqrtl(sqrtl(1-1.L/33554432)),c2=sqrtl(1-c1*c1);
  for(float value:initial.scale)close_math(value,c1+c2*rng.normal(),1e-3L,"independent radial correction");
  require(rng.draws==67141632,"exact initialization KISS draw count");
  require(initial.host[0]==rng.z&&initial.host[1]==rng.w&&initial.host[2]==rng.s&&initial.host[3]==rng.c&&initial.host[4]==rng.cached,"actual final KISS/cache state");
  close_math(initial.cn,rng.cn,1e-3L,"actual cached normal");
  printf("Initial normal diagnostics N=33554432 mean=%.12Lg variance=%.12Lg max_math_abs=%.12Lg draws=%llu\n",sum/33554432,sum2/33554432-powl(sum/33554432,2),initial_error,(unsigned long long)rng.draws);fflush(stdout);
  Snapshot warm=snapshot(prefix,1);
  require(std::memcmp(initial.host,warm.host,20)==0&&initial.cn==warm.cn,"warmup makes no host draws");
  exact(initial.scale.data(),warm.scale.data(),16384,"unchanged warmup corrections");
  std::vector<float> p=initial.pool,out(33554432);
  for(unsigned i=0;i<30;++i)reference(1,p.data(),out.data(),initial.scale.data(),16384);
  exact(p.data(),warm.pool.data(),p.size(),"full source warmup pool");exact(out.data(),warm.out.data(),out.size(),"full source warmup output");
  exact(p.data(),warm.refpool.data(),p.size(),"native CPU reference pool");exact(out.data(),warm.refout.data(),out.size(),"native CPU reference output");
  std::puts("PASS full 30-call source warmup/output/reference");fflush(stdout);
  warm=Snapshot();
  Snapshot final=snapshot(prefix,2);
  require(final.h[1]==initial.h[1]&&std::memcmp(initial.host,final.host,20)==0&&initial.cn==final.cn,"unchanged repeat/host state");
  exact(initial.scale.data(),final.scale.data(),16384,"unchanged final corrections");
  for(unsigned i=0;i<final.h[1];++i)reference(1,p.data(),out.data(),initial.scale.data(),16384);
  exact(p.data(),final.pool.data(),p.size(),"full source final pool");exact(out.data(),final.out.data(),out.size(),"full source final output");
  std::puts("PASS every full source call and final pool/output bitwise");fflush(stdout);
  // Last output is rounded FP32 scale*pre-pool; invert in LD then apply the
  // independent dense matrix. Absolute source 1e-3 bound includes that rounding.
  for(size_t i=0;i<p.size();++i)p[i]=final.out[i]/final.scale[i/2048];
  matrix_step(p.data(),final.pool.data(),1,16384);
  long double s1=0,s2=0,s3=0,s4=0,rad1=0,rad2=0,energy_error=0;
  uint64_t tails=0;float lo=INFINITY,hi=-INFINITY;
  for(unsigned b=0;b<16384;++b){
    long double e0=0,e1=0;
    for(unsigned j=0;j<2048;++j){long double x=initial.pool[b*2048+j],y=final.pool[b*2048+j],o=final.out[b*2048+j];
      e0+=x*x;e1+=y*y;s1+=o;s2+=o*o;s3+=o*o*o;s4+=o*o*o*o;
      if(fabsl(o)>3)++tails;
      lo=fminf(lo,o);hi=fmaxf(hi,o);
    }
    energy_error=fmaxl(energy_error,fabsl(e1-e0)/fmaxl(1,e0));
    close_math(e1,e0,1e-3L*fmaxl(1,e0),"1030-call orthogonal pool energy");
    for(unsigned l=0;l<256;++l)for(unsigned h=0;h<2;++h){long double r=0;for(unsigned j=0;j<4;++j){long double v=final.pool[b*2048+(h*4+j)*256+l];r+=v*v;}rad1+=r;rad2+=r*r;}
  }
  const long double n=33554432,q=n/4;
  printf("Final descriptive raw moments %.12Lg %.12Lg %.12Lg %.12Lg tails_abs_gt3=%llu min=%g max=%g radial4_mean=%.12Lg radial4_var=%.12Lg max_relative_pool_energy_drift=%.12Lg\n",s1/n,s2/n,s3/n,s4/n,(unsigned long long)tails,lo,hi,rad1/q,rad2/q-powl(rad1/q,2),energy_error);
  std::puts("LIMIT: fixed seed/shuffle every call; no independence, cryptographic or exact chi-square claim");
}
int main(int argc,char **argv){
  if(argc==3&&!strcmp(argv[1],"invalid-blocks")){float x=0;rng_wallace(1,&x,&x,&x,unsigned(strtoul(argv[2],nullptr,10)));return 2;}
  if(argc>2){fprintf(stderr,"Usage: %s [state-prefix]\n",argv[0]);return 1;}
  fixtures();if(argc==2){if(!strcmp(argv[1],"--full-shape"))full_shape();else full(argv[1]);}
  printf("PASS accuracy checks=%llu worst_math_abs=%.12Lg\n",(unsigned long long)checks,worst);return 0;
}
