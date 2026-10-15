#include "jacobi.hpp"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <limits>
#include <algorithm>
#include <stdexcept>
void initialize_data(float*);
void full_original_compare(const float*,const float*,const float*,const float*,const float*,const float*,int);
static uint64_t assertions=0,source_values=0,math_values=0;
static long double max_fixture_error=0;
static void need(bool ok,const char* message){++assertions;if(!ok)throw std::runtime_error(message);}
static bool bits(float a,float b){return memcmp(&a,&b,4)==0;}
static bool boundary(int x,int y,int n){return x==0||y==0||x==n-1||y==n-1;}
// Mathematically different row-major higher precision operator, test only.
static long double average(const float* f,int x,int y,int n) {
  return (static_cast<long double>(f[x-1+y*n])+f[x+1+y*n]+f[x+(y-1)*n]+f[x+(y+1)*n])/4;
}
static void check_step(const std::vector<float>& old,std::vector<float>& current,int n) {
  for(int y=0;y<n;++y)for(int x=0;x<n;++x){size_t i=size_t(y)*n+x;++math_values;need(std::isfinite(current[i]),"nonfinite fixture value");if(boundary(x,y,n))need(bits(current[i],old[i]),"source fixed boundary changed");else {long double expected=average(old.data(),x,y,n),error=fabsl(current[i]-expected);max_fixture_error=std::max(max_fixture_error,error);need(error<=1e-3L*std::max(1.L,fabsl(expected)),"independent equal-weight stencil differs");}}
}
static void fixtures() {
  const int sizes[]={0,1,2,3,4,15,16,17,31,33,65,129};
  for(int n:sizes)for(int family=0;family<3;++family){size_t count=size_t(n)*n;std::vector<float> old(count),current(count);for(int y=0;y<n;++y)for(int x=0;x<n;++x)old[x+y*n]=family==0?.25f:(family==1?x/8.f+y/16.f+.125f:float(x*x-y*y));current=old;
    work_updates=work_copies=0;float sum=jacobi_step(current.data(),old.data(),n);need(sum==0,"constant/affine/harmonic quadratic must be stationary");need(work_updates==uint64_t(std::max(0,n-2))*std::max(0,n-2),"all physical interior updates fixture");check_step(old,current,n);jacobi_copy(current.data(),old.data(),n);need(work_updates==work_copies,"all physical copy stages fixture");for(size_t i=0;i<count;++i)need(bits(old[i],current[i]),"copy/boundary harmonic fixture");
  }
  const int n=33;std::vector<float> old(n*n,0),current(n*n,0);old[16+16*n]=1;
  for(int step=0;step<12;++step){current=old;float sum=jacobi_step(current.data(),old.data(),n);if(step==0)need(sum==1.25f,"known impulse delta energy1+4/16");check_step(old,current,n);long double mass=0;for(float value:current){mass+=value;need(value>=0&&value<=1,"positive convex weights/max principle");}need(fabsl(mass-1)<1e-6L,"interior impulse mass before absorbing boundary reached");jacobi_copy(current.data(),old.data(),n);}
  for(int side:{17,32,65})for(int k:{1,2,5}){std::vector<float> a(side*side,0),b=a;std::vector<long double> exact(side*side,0);long double pi=acosl(-1.L),lambda=(cosl(pi*k/(side-1))+cosl(pi*2/(side-1)))/2;for(int y=1;y<side-1;++y)for(int x=1;x<side-1;++x)a[x+y*side]=float(exact[x+y*side]=sinl(pi*k*x/(side-1))*sinl(pi*2*y/(side-1)));
    for(int step=1;step<=19;++step){b=a;jacobi_step(b.data(),a.data(),side);check_step(a,b,side);long double multiplier=powl(lambda,step);for(size_t i=0;i<a.size();++i){++math_values;long double error=fabsl(b[i]-exact[i]*multiplier);max_fixture_error=std::max(max_fixture_error,error);need(error<=1e-3L,"Dirichlet eigenmode eigenvalue/power independent math");}jacobi_copy(b.data(),a.data(),side);}
  }
  // Full-size INITIALIZATION only: this is not a reduced native benchmark.
  const int full=2048;std::vector<float> initial(size_t(full)*full);initialize_data(initial.data());
  for(int y=0;y<full;++y)for(int x=0;x<full;++x){float expected=0;if(x==0||x==full-1)expected=sinf(y*2*M_PI/(full-1));else if(y==0||y==full-1)expected=sinf(x*2*M_PI/(full-1));need(bits(initial[x+y*full],expected),"literal full initial source angle/corner priority");if(boundary(x,y,full)){int s=(x==0||x==full-1)?y:x;long double mathematical=sinl(2*acosl(-1.L)*s/(full-1));need(fabsl(initial[x+y*full]-mathematical)<1e-6L,"independent sine boundary angle domain");}}
  need(converged(1e-5f,9999,10000,1e-5f),"source exact tolerance inclusive");need(!converged(std::nextafter(1e-5f,INFINITY),9999,10000,1e-5f),"source above tolerance fails");need(!converged(0,10000,10000,1e-5f),"source cap is strictly fewer than10000");need(!converged(NAN,1,10000,1e-5f),"native source NaN must fail");need(!converged(INFINITY,1,10000,1e-5f),"native source Inf must fail");
  printf("Jacobi known constant/affine/harmonic/eigenmode/impulse/mass/boundary/tail/cap math PASS max_fixture_abs=%.12Lg\n",max_fixture_error);
}
struct Record {float sum,error;};
struct Snapshot {
  uint32_t h[8];float tolerance;
  std::vector<float> initial,previous,current,old,sums,errors;
  uint64_t updates=0,copies=0;
};
static void get(FILE* f,void* data,size_t size,size_t count){if(fread(data,size,count,f)!=count)throw std::runtime_error("short actual Jacobi capture");}
static Snapshot read_snapshot(const char* path) {
  FILE* f=fopen(path,"rb");if(!f)throw std::runtime_error("actual capture open failed");Snapshot s;
  get(f,s.h,4,8);get(f,&s.tolerance,4,1);
  need(s.h[0]==0x4a414331&&s.h[1]==2048&&s.h[2]==10000&&s.h[3]>0&&s.h[3]<10000&&s.h[4]==1&&s.h[5]==4&&s.h[6]==s.h[3]&&s.h[7]==0&&bits(s.tolerance,1e-5f),"not original full Jacobi shape/limits/tolerance/convergence");
  size_t n=size_t(2048)*2048;s.initial.resize(n);s.previous.resize(n);s.current.resize(n);s.old.resize(n);
  get(f,s.initial.data(),4,n);get(f,s.previous.data(),4,n);get(f,s.current.data(),4,n);get(f,s.old.data(),4,n);
  std::vector<Record> records(s.h[3]);get(f,records.data(),sizeof(Record),records.size());s.sums.resize(records.size());s.errors.resize(records.size());
  for(size_t i=0;i<records.size();++i){s.sums[i]=records[i].sum;s.errors[i]=records[i].error;need(std::isfinite(records[i].sum)&&records[i].sum>=0&&std::isfinite(records[i].error)&&records[i].error>=0,"nonfinite/negative actual error trace");need(bits(records[i].error,sqrtf(records[i].sum/(2048*2048))),"actual source FP32 normalization changed");need(i+1==records.size()?records[i].error<=s.tolerance:records[i].error>s.tolerance,"original physical source stop/continue per iteration");}
  get(f,&s.updates,8,1);get(f,&s.copies,8,1);need(fgetc(f)==EOF,"extra actual capture data");fclose(f);
  need(s.updates==uint64_t(2046)*2046*s.h[3]&&s.copies==s.updates,"all physical original update/copy work");return s;
}
static void actual_math(const Snapshot& s) {
  const int n=2048;long double min=0,max=0;for(float v:s.initial){min=std::min(min,(long double)v);max=std::max(max,(long double)v);}
  std::vector<float> source_initial(size_t(n)*n);initialize_data(source_initial.data());
  long double last_energy=0,next_energy=0,last_max_stencil=0,residual_max=0,mass=0,asym=0,harmonic_gap=0,harmonic_energy=0;
  std::vector<long double> sine(n),ratio(n);long double pi=acosl(-1.L),angle=2*pi/(n-1),sigma=acoshl(2-cosl(angle));
  for(int i=0;i<n;++i){sine[i]=sinl(angle*i);ratio[i]=coshl(sigma*(i-(n-1)/2.L))/coshl(sigma*(n-1)/2.L);}
  for(int y=0;y<n;++y)for(int x=0;x<n;++x){size_t i=size_t(y)*n+x;++source_values;need(bits(s.initial[i],source_initial[i]),"all actual initial points vs actual original CPU initializer");++source_values;need(bits(s.current[i],s.old[i]),"all actual final explicit-copy fields differ");need(std::isfinite(s.previous[i])&&std::isfinite(s.current[i]),"all actual fields must be finite");need(s.current[i]>=min-1e-6L&&s.current[i]<=max+1e-6L,"all actual values violate maximum principle");mass+=s.current[i];
    if(boundary(x,y,n)){need(bits(s.current[i],s.initial[i])&&bits(s.previous[i],s.initial[i]),"all actual boundaries unchanged across all terminal states");continue;}
    // Literal source expression gives stricter bit gate for the actual last step.
    float literal=0.25f*(s.previous[i-1]+s.previous[i+1]+s.previous[i-n]+s.previous[i+n]);++source_values;need(bits(s.current[i],literal),"every actual final update differs from literal source FP32 body");
    long double predicted=average(s.previous.data(),x,y,n),error=fabsl(s.current[i]-predicted);++math_values;last_max_stencil=std::max(last_max_stencil,error);need(error<=1e-3L*std::max(1.L,fabsl(predicted)),"every actual final point vs independent stencil math");
    long double delta=(long double)s.current[i]-s.previous[i];last_energy+=delta*delta;
    long double residual=average(s.current.data(),x,y,n)-s.current[i];next_energy+=residual*residual;residual_max=std::max(residual_max,fabsl(residual));
    asym=std::max(asym,fabsl((long double)s.current[i]+s.current[(n-1-x)+(n-1-y)*n]));
    long double steady=sine[x]*ratio[y]+sine[y]*ratio[x],gap=s.current[i]-steady;harmonic_gap=std::max(harmonic_gap,fabsl(gap));harmonic_energy+=gap*gap;
  }
  // Reproduce the final source FLOAT reduction in its original i,j order.
  float source_sum=0;for(int x=1;x<n-1;++x)for(int y=1;y<n-1;++y){size_t i=size_t(y)*n+x;float df=s.current[i]-s.previous[i];source_sum+=df*df;}
  need(bits(source_sum,s.sums.back()),"actual final source FP32 reduction order differs");
  long double true_last=sqrtl(last_energy/(n*n)),next_rms=sqrtl(next_energy/(n*n));
  need(fabsl(mass)/(n*n)<1e-3L,"sine boundary near-antisymmetry mass bound");need(asym<1e-3L,"all actual antisymmetric sine reflection math bound");
  need(next_rms<=true_last+2e-7L,"convex Jacobi residual contraction with source FP32 roundoff allowance");
  printf("Full actual math PASS side=%d steps=%u updates=%llu copies=%llu last_stencil_max_abs=%.12Lg\n",n,s.h[3],(unsigned long long)s.updates,(unsigned long long)s.copies,last_max_stencil);
  printf("HONEST diagnostics source_RMS=%.12g true_recorded_delta_RMS=%.12Lg next_stencil_residual_RMS=%.12Lg max_residual=%.12Lg mean=%.12Lg antisym_max=%.12Lg steady_harmonic_gap_max=%.12Lg steady_harmonic_gap_RMS=%.12Lg (finite-iteration stopping, NOT a converged harmonic-solution accuracy claim)\n",s.errors.back(),true_last,next_rms,residual_max,mass/(n*n),asym,harmonic_gap,sqrtl(harmonic_energy/(n*n)));
}
int main(int argc,char**argv){try{if(argc==1)fixtures();else if(argc==3&&(strcmp(argv[1],"--artifact")==0||strcmp(argv[1],"--full-source")==0)){Snapshot s=read_snapshot(argv[2]);actual_math(s);if(strcmp(argv[1],"--full-source")==0)full_original_compare(s.initial.data(),s.previous.data(),s.current.data(),s.old.data(),s.sums.data(),s.errors.data(),s.h[3]);}else throw std::runtime_error("usage: check [--artifact|--full-source actual-capture]");printf("Jacobi source/math gates PASS assertions=%llu source_values=%llu math_values=%llu\n",(unsigned long long)assertions,(unsigned long long)source_values,(unsigned long long)math_values);return 0;}catch(const std::exception& e){fprintf(stderr,"Jacobi check FAIL: %s (assertions=%llu)\n",e.what(),(unsigned long long)assertions);return 1;}}
