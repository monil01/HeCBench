#include "types.h"
#include <cmath>
#include <cfloat>
#include <climits>
#include <cstring>
#include <cstdlib>
#include <stdexcept>
static std::uint64_t checks=0;
static long double max_residual=0,max_det_error=0;
static void require(bool condition,const char* message) {
  ++checks;if(!condition)throw std::runtime_error(message);
}
// Fraction-free elimination: independent of square roots/Cholesky/diagonal products.
// All actual input is small integral. A wider verifier-only integer avoids overflow.
__extension__ typedef __int128 Wide;
static Wide determinant_integer(const float* a,int stride,int n) {
  Wide b[121]={};for(int i=0;i<n;++i)for(int j=0;j<n;++j) {
    float x=a[i+j*stride];require(std::isfinite(x)&&std::fabs(x)<=32 && std::floor(x)==x,"exact-integer fixture domain");
    b[i*n+j]=static_cast<long long>(x);
  }
  Wide previous=1,sign=1;
  for(int k=0;k<n-1;++k) {
    int pivot=k;while(pivot<n && b[pivot*n+k]==0)++pivot;
    if(pivot==n)return 0;
    if(pivot!=k) {for(int j=0;j<n;++j){Wide t=b[k*n+j];b[k*n+j]=b[pivot*n+j];b[pivot*n+j]=t;}sign=-sign;}
    Wide p=b[k*n+k];
    for(int i=k+1;i<n;++i)for(int j=k+1;j<n;++j) {
      Wide numerator=b[i*n+j]*p-b[i*n+k]*b[k*n+j];
      require(previous && numerator%previous==0,"Bareiss exact division");
      b[i*n+j]=numerator/previous;
    }
    for(int i=k+1;i<n;++i)b[i*n+k]=0;
    previous=p;
  }
  return sign*b[n*n-1];
}
// An independently organized FP32 right-looking API-compatible source reference.
// Its internal rounding order is not asserted to match unavailable vendor code.
static int source_cpu(float* a,int n) {
  for(int k=0;k<n;++k) {
    if(!(a[k+k*n]>0))return k+1;
    a[k+k*n]=std::sqrt(a[k+k*n]);
    for(int i=k+1;i<n;++i)a[i+k*n]/=a[k+k*n];
    for(int j=k+1;j<n;++j)for(int i=j;i<n;++i)
      a[i+j*n]-=a[i+k*n]*a[j+k*n];
  }return 0;
}
bool mathematical_check(const float* input,const Record& actual,int n,bool verbose) {
  require(n>=1&&n<=11,"matrix domain");
  require(actual.info==0,"positive definite status");
  long double ld[121]={};
  for(int j=0;j<n;++j) {
    long double d=input[j+j*n];
    for(int k=0;k<j;++k)d-=ld[j+k*n]*ld[j+k*n];
    require(d>0,"independent LD positive pivot");ld[j+j*n]=sqrtl(d);
    for(int i=j+1;i<n;++i){long double v=input[i+j*n];for(int k=0;k<j;++k)v-=ld[i+k*n]*ld[j+k*n];ld[i+j*n]=v/ld[j+j*n];}
    require(determinant_integer(input,n,j+1)>0,"Sylvester exact positive leading minor");
  }
  float ref[121]={};std::memcpy(ref,input,n*n*sizeof(float));
  require(source_cpu(ref,n)==0,"independent source CPU potrf status");
  for(int j=0;j<n;++j)for(int i=0;i<n;++i) {
    if(i<j)require(std::memcmp(&actual.matrix[i+j*n],&input[i+j*n],4)==0,"upper triangle untouched");
    else {
      float x=actual.matrix[i+j*n];
      require(std::isfinite(x),"finite lower factor");
      // Source's existing absolute scalar criterion, not an invented larger one.
      require(fabsl((long double)x-ref[i+j*n])<0.05L,"FP32 source API-reference agreement");
      require(fabsl((long double)x-ld[i+j*n])<0.05L,"LD independent factor agreement");
    }
    long double sum=0,absolute=0;
    for(int k=0;k<=i && k<=j;++k) {
      long double t=(long double)actual.matrix[i+k*n]*actual.matrix[j+k*n];sum+=t;absolute+=fabsl(t);
    }
    long double residual=fabsl(sum-input[i+j*n]);
    long double bound=32.L*n*FLT_EPSILON*(fabsl(input[i+j*n])+absolute+1);
    require(residual<=bound,"independent full LLT reconstruction residual");
    if(residual>max_residual)max_residual=residual;
  }
  float product=1;
  for(int j=0;j<n;++j) {
    require(std::memcmp(&actual.diagonal[j],&actual.matrix[j*(n+1)],4)==0,"actual stride extraction");
    require(actual.diagonal[j]>0,"positive diagonal");
    product*=actual.diagonal[j];
  }
  require(std::memcmp(&product,&actual.product,4)==0,"canonical FP32 product reference");
  float square=product*product;
  require(std::memcmp(&square,&actual.result,4)==0,"FP32 final square");
  long double exact=(long double)determinant_integer(input,n,n);
  long double error=fabsl((long double)actual.result-exact);
  require(std::isfinite(actual.result)&&error<0.05L,"exact Bareiss determinant unchanged strict source tolerance");
  if(error>max_det_error)max_det_error=error;
  if(verbose)std::printf("independent exact determinant=%.0Lf actual=%.9g error=%.12Lg\n",exact,actual.result,error);
  return true;
}
static Record run_fixture(const float* input,int n) {
  Record r{};std::memcpy(r.matrix,input,n*n*4);r.info=factor_lower(r.matrix,n);
  r.product=diagonal_product(r.matrix,n,r.diagonal);r.result=r.product*r.product;return r;
}
static void fixtures() {
  Record r=run_fixture(original_matrix,11);mathematical_check(original_matrix,r,11,true);
  require(determinant_integer(original_matrix,11,11)==2048,"original exact determinant 2048");
  for(int n=1;n<=11;++n) {
    float a[121]={};for(int i=0;i<n;++i)for(int j=0;j<n;++j)a[i+j*n]=(i==j?2.f:0.f)+1.f;
    r=run_fixture(a,n);mathematical_check(a,r,n,false);
  }
  float singular[4]={1,1,1,1};r=run_fixture(singular,2);require(r.info==2,"singular second leading minor");
  float indefinite[4]={1,2,2,1};r=run_fixture(indefinite,2);require(r.info==2,"indefinite second pivot");
  float upper[4]={4,2,999,2};r=run_fixture(upper,2);
  require(r.info==0 && r.matrix[2]==999 && r.matrix[0]==2 && r.matrix[1]==1 && r.matrix[3]==1,"lower-only API ignores and preserves upper");
  std::printf("PASS fixtures checks=%llu\n",(unsigned long long)checks);
}
int main(int argc,char** argv) {
  try {
    if(argc==1) {fixtures();return 0;}
    if(argc!=2)throw std::runtime_error("usage: accuracy [actual-capture]");
    FILE* f=std::fopen(argv[1],"rb");if(!f)throw std::runtime_error("cannot open actual capture");
    std::uint32_t h[4];require(std::fread(h,sizeof(h),1,f)==1,"header read");
    require(h[0]==0x44455431&&h[1]==11&&h[2]>0&&h[2]<=INT_MAX&&h[3]==sizeof(Record),"capture header");
    float input[121];require(std::fread(input,sizeof(input),1,f)==1,"actual input read");
    require(std::memcmp(input,original_matrix,sizeof(input))==0,"all original input bits");
    for(std::uint32_t i=0;i<h[2];++i) {
      Record r{};require(std::fread(&r,sizeof(r),1,f)==1,"complete actual state");
      require(r.call==i,"physical call sequence");mathematical_check(input,r,11,false);
    }
    require(std::fgetc(f)==EOF&&!std::ferror(f),"no trailing/truncated input");
    require(std::fclose(f)==0,"capture close");
    std::printf("PASS all_actual calls=%u fields_per_call=136 checks=%llu max_LLT_residual=%.12Lg max_exact_det_error=%.12Lg\n",h[2],(unsigned long long)checks,max_residual,max_det_error);
    return 0;
  } catch(const std::exception& e) {std::fprintf(stderr,"FAIL %s checks=%llu\n",e.what(),(unsigned long long)checks);return 2;}
}
