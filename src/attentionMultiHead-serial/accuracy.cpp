#include "types.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include <stdexcept>
#include <climits>
static std::uint64_t checks=0;
static long double max_error=0;
static void require(bool b,const char* m){++checks;if(!b)throw std::runtime_error(m);}
static std::uint32_t bits(float f){std::uint32_t x;std::memcpy(&x,&f,4);return x;}
struct Rand31 {
  std::uint32_t state[344];std::uint64_t next=344;
  Rand31(){state[0]=123;for(int i=1;i<31;++i)state[i]=(16807ULL*state[i-1])%2147483647;
    for(int i=31;i<34;++i)state[i]=state[i-31];
    for(int i=34;i<344;++i)state[i]=state[i-31]+state[i-3];}
  std::uint32_t get(){std::uint32_t v=state[(next-31)%344]+state[(next-3)%344];state[next%344]=v;++next;return v>>1;}
};
static std::uint32_t rounded_ratio_bits(std::uint32_t n) {
  if(!n)return 0;
  int e=0;for(std::uint32_t x=n;x>>=1;)++e;
  std::uint32_t u;
  if(e<=23)u=n<<(23-e);
  else {int shift=e-23;u=n>>shift;std::uint32_t rem=n&((1U<<shift)-1),half=1U<<(shift-1);
    if(rem>half||(rem==half&&(u&1)))++u;
    if(u==(1U<<24)){u>>=1;++e;}}
  return std::uint32_t(e+127-31)<<23|(u&0x7fffff);
}
static void verify(const Shape& p,const float* q,const float* k,const float* v,const float* actual,const float* ref) {
  const int features=p.heads*p.dim,qn=p.beams*features;
  std::vector<float> cpu(qn);
  mha_reference(q,k,v,p.beams,p.steps,features,features,p.heads,p.scale,64,cpu.data());
  for(int i=0;i<qn;++i){require(bits(cpu[i])==bits(ref[i]),"all original source CPU bits");
    require(bits(cpu[i])==bits(actual[i]),"all production/source FP32 bits");}
  for(int b=0;b<p.beams;++b)for(int h=0;h<p.heads;++h) {
    std::vector<long double> scores(p.steps),weights(p.steps);
    long double maximum=(float)-1e-20f;
    for(int t=0;t<p.steps;++t) {
      long double dot=0;for(int d=0;d<p.dim;++d)dot+=(long double)q[b*features+h*p.dim+d]*k[(b*p.steps+t)*features+h*p.dim+d];
      scores[t]=dot*p.scale;maximum=std::max(maximum,scores[t]);
    }
    long double denominator=0;
    for(int t=0;t<p.steps;++t){weights[t]=expl(std::max(-64.L,scores[t]-maximum));denominator+=weights[t];}
    long double total=0;for(int t=0;t<p.steps;++t){weights[t]/=denominator;total+=weights[t];require(weights[t]>0&&weights[t]<=1,"positive clipped softmax weights");}
    require(fabsl(total-1)<1e-12L,"LD normalized weights");
    for(int d=0;d<p.dim;++d) {
      long double value=0,minv=INFINITY,maxv=-INFINITY;
      for(int t=0;t<p.steps;++t){float x=v[(b*p.steps+t)*features+h*p.dim+d];value+=weights[t]*x;minv=std::min(minv,(long double)x);maxv=std::max(maxv,(long double)x);}
      float output=actual[b*features+h*p.dim+d];long double error=fabsl(output-value);
      require(std::isfinite(output)&&error<=1e-3L,"independent clipped-softmax weighted operator unchanged abs1e-3");
      require(output>=minv-1e-3L&&output<=maxv+1e-3L,"convex hull output");
      max_error=std::max(max_error,error);
    }
  }
}
static void fixtures() {
  for(int dim: {1,2,7,64,256,511})for(int steps:{1,3,9}) {
    if(dim+steps>512)continue;
    Shape p{1,2,3,dim,steps,1.f/std::sqrt((float)dim)};
    int qn=p.beams*p.heads*p.dim,kn=qn*p.steps;
    std::vector<float> q(qn),k(kn),v(kn),out(qn),ref(qn);
    for(int i=0;i<qn;++i)q[i]=float(i%11-5)*.125f;
    for(int i=0;i<kn;++i){k[i]=float(i%17-8)*.125f;v[i]=float(i%23-11)*.25f;}
    mha_serial(q.data(),k.data(),v.data(),p.beams,p.steps,p.heads*p.dim,p.heads*p.dim,p.heads,p.scale,64,out.data(),dim);
    mha_reference(q.data(),k.data(),v.data(),p.beams,p.steps,p.heads*p.dim,p.heads*p.dim,p.heads,p.scale,64,ref.data());
    verify(p,q.data(),k.data(),v.data(),out.data(),ref.data());
    // Zero logits -> uniform weights, constant V -> preserved constant.
    std::fill(q.begin(),q.end(),0);std::fill(v.begin(),v.end(),.25f);
    mha_serial(q.data(),k.data(),v.data(),p.beams,p.steps,p.heads*p.dim,p.heads*p.dim,p.heads,p.scale,64,out.data(),dim);
    for(float x:out)require(std::fabs(x-.25f)<1e-6f,"zero-logit constant value fixture");
  }
  // Highly negative logits exercise the ORIGINAL max initializer and clamp.
  Shape p{1,1,1,1,3,1};float q[1]={-100},k[3]={1,2,3},v[3]={0,3,6},a[1],ref[1];
  mha_serial(q,k,v,1,3,1,1,1,1,64,a,1);mha_reference(q,k,v,1,3,1,1,1,1,64,ref);
  verify(p,q,k,v,a,ref);require(std::fabs(a[0]-3)<1e-6f,"clipped source is NOT unclipped ideal softmax");
  Rand31 rng;std::srand(123);
  for(int i=0;i<10000;++i){unsigned r=rng.get();require(r==(unsigned)std::rand(),"independent31word glibc RNG");require(bits(r/(float)RAND_MAX)==rounded_ratio_bits(r),"integer nearest-even input mapping");}
  std::printf("PASS fixtures checks=%llu max_LD_error=%.12Lg\n",(unsigned long long)checks,max_error);
}
int main(int argc,char** argv) {
  try {
    if(argc==1){fixtures();return 0;}require(argc==2,"usage accuracy [capture]");
    FILE* f=std::fopen(argv[1],"rb");require(f,"capture open");
    Shape p{};std::uint64_t calls;
    require(std::fread(&p,sizeof(p),1,f)==1&&std::fread(&calls,8,1,f)==1,"capture header");
    require(p.repeat>0&&calls==(unsigned)p.repeat&&p.beams>0&&p.heads>0&&p.dim>0&&p.steps>0&&p.dim<=511&&p.steps<=512-p.dim,"capture shape/call domain");
    long long q64=1LL*p.beams*p.heads;
    require(q64<=INT_MAX/p.dim,"source query index domain");q64*=p.dim;
    require(q64<=INT_MAX/p.steps,"source index domain");
    require((q64*3+q64*p.steps*2)*4<100000000,"bounded capture budget");
    int qn=(int)q64,kn=qn*p.steps;
    require(bits(p.scale)==bits(std::sqrt(p.heads*1.f/(p.heads*p.dim))),"source scale bits");
    std::vector<float> q(qn),k(kn),v(kn),a(qn),ref(qn);
    for(auto* x:{&q,&k,&v,&a,&ref})require(std::fread(x->data(),4,x->size(),f)==x->size(),"whole actual fields");
    require(std::fgetc(f)==EOF&&!std::ferror(f),"no trailing/truncated fields");require(std::fclose(f)==0,"capture close");
    Rand31 rng;std::srand(123);
    for(const auto* x:{&q,&k,&v})for(float actual:*x) {
      unsigned r=rng.get();require(r==(unsigned)std::rand(),"exact source and independent RNG draws");
      require(bits(actual)==rounded_ratio_bits(r),"all actual RNG input bits nearest even");
    }
    verify(p,q.data(),k.data(),v.data(),a.data(),ref.data());
    std::printf("PASS allactual calls=%llu shape=%dx%dx%dx%d input_words=%d output_words=%d checks=%llu max_LD_error=%.12Lg\n",(unsigned long long)calls,p.beams,p.heads,p.dim,p.steps,qn+2*kn,2*qn,(unsigned long long)checks,max_error);
    return 0;
  } catch(const std::exception& e){std::fprintf(stderr,"FAIL %s checks=%llu\n",e.what(),(unsigned long long)checks);return 2;}
}
