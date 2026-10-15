#include "functions.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <stdexcept>
#include <climits>
#include <algorithm>
static_assert(sizeof(float)==4 && sizeof(double)==8,"source binary32/64 context");
static std::uint64_t checks=0;
static long double max_partial_rel=0,max_global_rel=0;
static void require(bool b,const char* m){++checks;if(!b)throw std::runtime_error(m);}
static std::uint32_t bits(float f){std::uint32_t x;std::memcpy(&x,&f,4);return x;}
struct Rand31 {
  std::uint32_t x[344];std::uint64_t next=344;
  Rand31(){x[0]=1;for(int i=1;i<31;++i)x[i]=(16807ULL*x[i-1])%2147483647;
    for(int i=31;i<34;++i)x[i]=x[i-31];
    for(int i=34;i<344;++i)x[i]=x[i-31]+x[i-3];}
  unsigned get(){unsigned v=x[(next-31)%344]+x[(next-3)%344];x[next%344]=v;++next;return v>>1;}
};
static std::uint32_t rounded_integer(unsigned n) {
  if(!n)return 0;
  int e=0;for(unsigned x=n;x>>=1;)++e;
  if(e<=23)return n;
  int shift=e-23;unsigned u=n>>shift,rem=n&((1U<<shift)-1),half=1U<<(shift-1);
  if(rem>half||(rem==half&&(u&1)))++u;
  return u<<shift;
}
static std::uint64_t numerator(float f) {
  auto b=bits(f);require((b>>31)==0 && std::isfinite(f)&&f<=1,"finite original nonnegative input range");
  if(!b)return 0;
  int shift=int((b>>23)&255)-119;std::uint64_t mantissa=(b&0x7fffff)|0x800000;
  if(shift>=0)return mantissa<<shift;
  require(shift>=-23 && (mantissa&((UINT64_C(1)<<(-shift))-1))==0,"exact original integer divided by2^31");
  return mantissa>>(-shift);
}
static void partial_math(const float* a,const float* ref,const std::uint64_t* exact) {
  for(int t=0;t<ACCUM_N;++t) {
    require(bits(a[t])==bits(ref[t]),"all actual original strided FP32 source partial bits");
    long double expected=std::ldexp((long double)exact[t],-31);
    long double relative=expected?fabsl((long double)a[t]-expected)/expected:fabsl(a[t]);
    require(std::isfinite(a[t])&&relative<1e-5L,"independent exact-input partial sum source relative1e-5");
    max_partial_rel=std::max(max_partial_rel,relative);
  }
}
static void fixtures() {
  for(int slots:{1,2,3,4,5,6,7,8})for(int n:{17,257,8193,16387}) {
    int total=0;
    for(int p=0;p<slots;++p) {
      int m=n/slots+(p<n%slots);total+=m;
      std::vector<float> input(m),device(m),a(ACCUM_N),ref(ACCUM_N);
      std::vector<std::uint64_t> exact(ACCUM_N);
      for(int j=0;j<m;++j){input[j]=float((j*17+p)%32)/32;exact[j%ACCUM_N]+=std::uint64_t((j*17+p)%32)<<26;}
      auto before=kernel_calls,copy_before=transfer_calls;
      copy_buffer(device.data(),input.data(),m);reduce_kernel(a.data(),device.data(),m);
      source_partials(ref.data(),input.data(),m);partial_math(a.data(),ref.data(),exact.data());
      require(kernel_calls-before==1&&transfer_calls-copy_before==1,"physical opaque kernel/input copy calls");
      require(!std::memcmp(input.data(),device.data(),std::size_t(m)*4),"complete real input copy");
    }
    require(total==n,"odd source partition conservation");
  }
  Rand31 r;std::srand(1);
  for(int i=0;i<10000;++i) {
    unsigned v=r.get();require(v==unsigned(std::rand()),"independent glibc default-seed1 recurrence");
    float expected=std::ldexp(float(rounded_integer(v)),-31);
    require(bits(v/(float)RAND_MAX)==bits(expected),"independent integer RNE source mapping");
  }
  std::printf("PASS fixtures checks=%llu max_partial_rel=%.12Lg\n",(unsigned long long)checks,max_partial_rel);
}
struct Fields {int n;std::vector<float> input,ref;std::vector<std::uint64_t> exact;};
int main(int argc,char** argv) {
  try {
    if(argc==1){fixtures();return 0;}require(argc==2,"usage accuracy [actual capture]");
    FILE* f=std::fopen(argv[1],"rb");require(f,"open actual evidence");
    std::uint64_t h[5];require(std::fread(h,sizeof(h),1,f)==1,"header read");
    require(h[0]==UINT64_C(0x534d443030303031)&&h[1]==DATA_N&&h[2]>=1&&h[2]<=INT_MAX&&h[3]>=1&&h[3]<=8&&h[4]==ACCUM_N,"original capture shape");
    const int slots=int(h[3]);require(40+8*h[3]+4*h[1]+h[2]*(4+h[3]*ACCUM_N*4)+4*h[3]+36<=500000000,"capture budget");
    Fields p[8];Rand31 rng;std::srand(1);std::uint64_t exact_total=0;double cpu=0;
    for(int d=0;d<slots;++d) {
      std::uint64_t n;require(std::fread(&n,8,1,f)==1&&n==h[1]/slots+(unsigned(d)<h[1]%slots),"original full partition size");
      p[d].n=int(n);p[d].input.resize(n);p[d].ref.resize(ACCUM_N);p[d].exact.resize(ACCUM_N);
      require(std::fread(p[d].input.data(),4,n,f)==n,"every actual input word");
      for(int j=0;j<p[d].n;++j) {
        unsigned r=rng.get();require(r==unsigned(std::rand()),"all source and independent RNG draws");
        float value=p[d].input[j],expected=std::ldexp(float(rounded_integer(r)),-31);
        require(bits(value)==bits(expected),"all actual input IEEE nearest mapping");
        auto exact=numerator(value);p[d].exact[j%ACCUM_N]+=exact;exact_total+=exact;
        cpu+=value;
      }
      source_partials(p[d].ref.data(),p[d].input.data(),p[d].n);
    }
    float a[ACCUM_N],last[8][ACCUM_N];
    for(std::uint64_t k=0;k<h[2];++k) {
      std::uint32_t i;require(std::fread(&i,4,1,f)==1&&i==k,"actual full repetition sequence");
      for(int d=0;d<slots;++d) {
        require(std::fread(a,4,ACCUM_N,f)==ACCUM_N,"every actual partial snapshot");
        partial_math(a,p[d].ref.data(),p[d].exact.data());
        if(k+1==h[2])std::memcpy(last[d],a,sizeof(a));
      }
    }
    float expected_gpu=0;
    for(int d=0;d<slots;++d) {
      float actual,ref=0;for(float x:last[d])ref+=x;
      require(std::fread(&actual,4,1,f)==1&&bits(actual)==bits(ref),"source final FP32 partial leftfold each plan");
      expected_gpu+=ref;
    }
    float gpu;double actual_cpu,actual_diff;std::uint64_t kernels,copies;
    require(std::fread(&gpu,4,1,f)==1&&std::fread(&actual_cpu,8,1,f)==1&&std::fread(&actual_diff,8,1,f)==1&&std::fread(&kernels,8,1,f)==1&&std::fread(&copies,8,1,f)==1,"final source CPU/GPU/call fields");
    require(bits(gpu)==bits(expected_gpu)&&!std::memcmp(&cpu,&actual_cpu,8),"original FP32 GPU plus FP64 CPU source bits");
    double diff=std::fabs(cpu-gpu)/std::fabs(cpu);
    require(std::isfinite(diff)&&diff<1e-5&&!std::memcmp(&diff,&actual_diff,8),"unchanged STRICT native relative1e-5");
    long double real=std::ldexp((long double)exact_total,-31);
    max_global_rel=fabsl((long double)gpu-real)/real;
    require(max_global_rel<1e-5L&&fabsl((long double)actual_cpu-real)/real<1e-5L,"independent exact integer input global sum");
    require(kernels==h[2]*slots&&copies==2*kernels,"all source actual kernel and transfer calls");
    require(std::fgetc(f)==EOF&&!std::ferror(f),"no trailing/short capture");require(std::fclose(f)==0,"close evidence");
    std::printf("PASS allactual N=%d slots=%d repeat=%llu kernels=%llu input_words=%d partial_words=%llu checks=%llu max_partial_rel=%.12Lg exact_global_rel=%.12Lg source_CPU_bits_exact\n",DATA_N,slots,(unsigned long long)h[2],(unsigned long long)kernels,DATA_N,(unsigned long long)(h[2]*slots*ACCUM_N),(unsigned long long)checks,max_partial_rel,max_global_rel);
    return 0;
  }catch(const std::exception& e){std::fprintf(stderr,"FAIL %s checks=%llu\n",e.what(),(unsigned long long)checks);return 2;}
}
