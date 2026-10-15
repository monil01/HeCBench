#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <vector>
#include <string>
#include <algorithm>
#include "../types.h"
static uint64_t checks=0;
static void require(bool ok,const char* why){++checks;if(!ok){std::fprintf(stderr,"FAIL %s check=%llu\n",why,(unsigned long long)checks);std::exit(1);}}
static long double distance_actual(const FP* a,const FP*b,int i,int j,int n,int p) {
  long double affinity=0;
  for(int k=0;k<n;++k)affinity+=sqrtl((long double)a[i*n+k]*(long double)b[k*p+j]);
  return sqrtl(std::max(0.0L,1-affinity));
}
static void fixtures() {
  long double maxerr=0;unsigned quality_failures=0;
  for(int m:{1,3,8})for(int n:{2,3,7,16,33})for(int p:{1,5,17}) {
    std::vector<FP>a(m*n),b(n*p),out(m*p),cpu(m*p,0);
    // Different distributions on EVERY row; forbids uniform/column-only code.
    for(int i=0;i<m;++i) {
      FP total=0;for(int k=0;k<n;++k){a[i*n+k]=FP((i+3)*(k+7)%19+1);total+=a[i*n+k];}
      for(int k=0;k<n;++k)a[i*n+k]/=total;
    }
    for(int j=0;j<p;++j){FP total=0;for(int k=0;k<n;++k){b[k*p+j]=FP((k+5)*(j+11)%29+1);total+=b[k*p+j];}for(int k=0;k<n;++k)b[k*p+j]/=total;}
    for(int r=0;r<3;++r)hellinger(a.data(),b.data(),out.data(),m,n,p);
    for(int i=0;i<m;++i)for(int k=0;k<n;++k)for(int j=0;j<p;++j)cpu[i*p+j]+=SQRT(a[i*n+k]*b[k*p+j]);
    for(int i=0;i<m;++i)for(int j=0;j<p;++j){
      size_t q=size_t(i)*p+j;FP value=FP(1)-cpu[q];FP gate=!std::signbit(value);cpu[q]=SQRT(gate*value);
      require(std::memcmp(&out[q],&cpu[q],sizeof(FP))==0,"bounded exact i-k-j source control");
      long double expected=distance_actual(a.data(),b.data(),i,j,n,p);
      long double error=fabsl((long double)out[q]-expected);maxerr=std::max(maxerr,error);
      if(!(error<1e-5L))++quality_failures;
    }
  }
  // Closed known probabilities: identical delta, disjoint delta and uniform
  // versus delta. Gate negative zero is source semantics, not fmax replacement.
  FP a[]={1,0,0,1},b[]={1,0,0,1},out[4];hellinger(a,b,out,2,2,2);
  require(out[0]==0 && out[1]==1 && out[2]==1 && out[3]==0,"known delta probabilities");
  FP uniform[]={FP(.5),FP(.5)};hellinger(uniform,b,out,1,2,2);
  long double known=sqrtl(1-1/sqrtl(2.0L));
  require(fabsl((long double)out[0]-known)<1e-5L && out[0]==out[1],"known uniform delta Hellinger");
  FP too_large[]={FP(4)},unit[]={FP(1)},special[1];hellinger(too_large,unit,special,1,1,1);
  require(special[0]==0 && std::signbit(special[0]),"negative gate multiplication preserves -zero");
  FP nan[]={std::nan("")};hellinger(nan,unit,special,1,1,1);require(std::isnan(special[0]),"source NaN propagation");
  // Ill-conditioned identical large uniform probabilities: quantify any source
  // math failure explicitly, never silently loosen original absolute1e-5.
  for(int n:{3,7,1536}) {
    std::vector<FP>u(n,FP(1)/n);FP result;
    hellinger(u.data(),u.data(),&result,1,n,1);
    long double ideal=0,error=fabsl((long double)result-ideal);
    std::printf("quality identical_uniform n=%d source=%.17g ideal=0 error=%.10Lg under_original_1e-5=%s\n",n,double(result),error,error<1e-5L?"yes":"NO");
    if(!(error<1e-5L))++quality_failures;
  }
  std::printf("source/independent fixture checks=%llu bounded_max_actual_LD_error=%.10Lg quality_failures=%u\n",(unsigned long long)checks,maxerr,quality_failures);
  // Distinguish source correctness from mathematical quality; caller records
  // this diagnostic exit2 rather than treating it as ordinary PASS.
  if(quality_failures)std::exit(2);
  std::puts("PASS independent/source/knownprobability/row/gate fixtures");
}
static std::vector<FP> load(const char*dir,const char*name,size_t count) {
  std::string path=std::string(dir)+"/"+name;FILE*f=std::fopen(path.c_str(),"rb");require(f!=nullptr,"capture open");
  std::vector<FP>x(count);require(std::fread(x.data(),sizeof(FP),count,f)==count,"capture full fields");require(std::fgetc(f)==EOF,"capture exact EOF");require(std::fclose(f)==0,"capture close");return x;
}
static void actual(const char*dir,int m,int n,int p) {
  require(m>0 && n>0 && p>0 && int64_t(m)*n<=INT32_MAX && int64_t(n)*p<=INT32_MAX && int64_t(m)*p<=INT32_MAX,"shape positive and index-safe");
  auto a=load(dir,"a.bin",size_t(m)*n),b=load(dir,"b.bin",size_t(n)*p),cpu=load(dir,"c_host.bin",size_t(m)*p),back=load(dir,"c_back.bin",size_t(m)*p);
  FP uniform=FP(1)/n;
  for(FP x:a)require(std::memcmp(&x,&uniform,sizeof(FP))==0,"EVERY actual a element uniform before independent reuse");
  std::vector<int>raw(size_t(n)*p);std::vector<uint64_t>totals(p,0);
  std::srand(123);for(size_t q=0;q<raw.size();++q){raw[q]=std::rand()%256;totals[q%p]+=unsigned(raw[q]);}
  long double max_norm=0,max_mass=0;
  for(int j=0;j<p;++j) {
    FP sum=0;for(int k=0;k<n;++k)sum+=FP(raw[k*p+j]);require(sum>0,"source column nonzero");
    long double mass=0;
    for(int k=0;k<n;++k){FP normalized=FP(raw[k*p+j])/sum;FP x=b[k*p+j];require(std::memcmp(&x,&normalized,sizeof(FP))==0,"source every RNG/normalization field");require(std::isfinite(x)&&x>=0,"actual normalized finite domain");max_norm=std::max(max_norm,fabsl((long double)x-(long double)raw[k*p+j]/totals[j]));mass+=x;}
    max_mass=std::max(max_mass,fabsl(mass-1));
  }
  // Reuse columns ONLY here, after all actual a rows individually checked.
  std::vector<long double>math(p),ideal(p),physical(p);
  for(int j=0;j<p;++j) {
    math[j]=distance_actual(a.data(),b.data(),0,j,n,p);
    long double exact_square=0,actual_square=0;
    for(int k=0;k<n;++k){
      long double ideal_a=1.0L/n,ideal_b=(long double)raw[k*p+j]/totals[j];
      long double d=sqrtl(ideal_a)-sqrtl(ideal_b);exact_square+=d*d/2;
      long double actual_d=sqrtl((long double)a[k])-sqrtl((long double)b[k*p+j]);actual_square+=actual_d*actual_d/2;
    }
    ideal[j]=sqrtl(exact_square);physical[j]=sqrtl(actual_square);
  }
  long double source_error=0,math_error=0,ideal_error=0,physical_error=0;uint64_t failures=0,bitdiff=0;
  for(int i=0;i<m;++i)for(int j=0;j<p;++j){
    size_t q=size_t(i)*p+j;require(std::isfinite(back[q])&&std::isfinite(cpu[q]),"all actual output/source finite");
    long double source=fabsl((long double)back[q]-cpu[q]);source_error=std::max(source_error,source);
    require(FABS(back[q]-cpu[q])<1e-5,"every actual original source predicate");
    if(std::memcmp(&back[q],&cpu[q],sizeof(FP)))++bitdiff;
    long double e=std::max(fabsl((long double)back[q]-math[j]),fabsl((long double)cpu[q]-math[j]));
    long double ie=std::max(fabsl((long double)back[q]-ideal[j]),fabsl((long double)cpu[q]-ideal[j]));
    long double pe=std::max(fabsl((long double)back[q]-physical[j]),fabsl((long double)cpu[q]-physical[j]));
    math_error=std::max(math_error,e);ideal_error=std::max(ideal_error,ie);physical_error=std::max(physical_error,pe);
    if(!(e<1e-5L && ie<1e-5L && pe<1e-5L))++failures;
  }
  std::printf("actual fields=%llu precision_bytes=%zu source_abs=%.10Lg source_bitdiff=%llu LD_actual_abs=%.10Lg ideal_integer_probability_abs=%.10Lg actual_rootdiff_abs=%.10Lg normalization_abs=%.10Lg column_mass_abs=%.10Lg math_failures=%llu checks=%llu\n",(unsigned long long)(size_t(m)*n+size_t(n)*p+2*size_t(m)*p),sizeof(FP),source_error,(unsigned long long)bitdiff,math_error,ideal_error,physical_error,max_norm,max_mass,(unsigned long long)failures,(unsigned long long)checks);
  if(failures)std::exit(2);
  std::puts("PASS full actual sourceCPU + independent LD stored/ideal probabilities");
}
int main(int argc,char**argv){if(argc==1)fixtures();else if(argc==5)actual(argv[1],std::atoi(argv[2]),std::atoi(argv[3]),std::atoi(argv[4]));else return 1;return 0;}
