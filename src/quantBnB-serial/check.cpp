#include "quant.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <climits>
#include <cfenv>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <map>
#include <fstream>
#include <sstream>

static unsigned long long checks=0;
static void expect(bool ok,const char *what){++checks;if(!ok)throw std::runtime_error(what);}
static uint32_t bits(float x){uint32_t b;std::memcpy(&b,&x,4);return b;}
static unsigned round_even(long double x){long double low=std::floor(x),f=x-low;unsigned n=(unsigned)low;return n+(f>.5L || (f==.5L&&(n&1)));}
// Independently form IEEE FP32 RNE bits from an exact LD midpoint. Not a
// production midpoint calculation or call to dQuantize.
static float fp32_rne(long double x){
  uint32_t sign=std::signbit(x)?0x80000000U:0,b;
  x=std::fabs(x);
  if(x==0)b=sign;
  else {
    int e;std::frexp(x,&e);
    if(e<-125)b=sign|round_even(std::ldexp(x,149));
    else {unsigned sig=round_even(std::ldexp(x,24-e));if(sig==(1U<<24)){sig>>=1;++e;}b=e>128?sign|0x7f800000U:sign|((uint32_t)(e+126)<<23)|(sig-(1U<<23));}
  }
  float result;std::memcpy(&result,&b,4);return result;
}
struct Cells {
  float *q;
  float boundary[255];
  explicit Cells(float *table):q(table){
    expect(std::fegetround()==FE_TONEAREST,"source IEEE RNE environment");
    for(int i=0;i<256;++i){expect(std::isfinite(q[i]),"finite native codebook");if(i)expect(q[i]>q[i-1],"strict codebook monotonicity");}
    for(int i=0;i<255;++i){
      long double real=((long double)q[i]+q[i+1])/2;
      boundary[i]=fp32_rne(real);
      float source_sum=q[i]+q[i+1];float source_mid=source_sum*.5f;
      expect(bits(boundary[i])==bits(source_mid),"independent IEEE midpoint vs actual rounded source threshold");
      if(i)expect(boundary[i]>boundary[i-1],"strict rounded cell boundaries");
    }
  }
  int rounded(float x)const{
    int lo=0,hi=255;
    while(lo<hi){int i=(lo+hi)/2;bool above=x>boundary[i] || (x==boundary[i]&&(i&1));if(above)lo=i+1;else hi=i;}
    return lo;
  }
  int nearest(float x)const{
    int lo=0,hi=256;
    while(lo<hi){int m=(lo+hi)/2;if(q[m]<x)lo=m+1;else hi=m;}
    if(lo==0)return 0;if(lo==256)return 255;
    long double left=std::fabs((long double)x-q[lo-1]),right=std::fabs((long double)x-q[lo]);
    if(left<right)return lo-1;if(right<left)return lo;
    return (lo&1)?lo-1:lo; // proved source index-even tie, not always lower.
  }
};
struct MT {
  uint32_t state[624];unsigned cursor;uint64_t calls;
  explicit MT(uint32_t seed):cursor(624),calls(0){state[0]=seed;for(unsigned i=1;i<624;++i)state[i]=(uint32_t)(1812433253ULL*(state[i-1]^(state[i-1]>>30))+i);}
  uint32_t next(){
    if(cursor==624){
      // Single in-place cyclic recurrence, unlike library's split optimized loops.
      for(unsigned i=0;i<624;++i){uint32_t joined=(state[i]&0x80000000U)|(state[(i+1)%624]&0x7fffffffU);state[i]=state[(i+397)%624]^(joined>>1)^((joined&1)?0x9908b0dfU:0);}
      cursor=0;
    }
    uint32_t z=state[cursor++];z^=z>>11;z^=(z<<7)&0x9d2c5680U;z^=(z<<15)&0xefc60000U;z^=z>>18;++calls;return z;
  }
};
struct Gaussian {
  MT mt;bool saved;float spare;uint64_t rejected;
  Gaussian():mt(19937),saved(false),spare(0),rejected(0){}
  float unit(){float u=(float)mt.next()/4294967296.f;if(u>=1.f)u=std::nextafter(1.f,0.f);return u;}
  float next(){
    float result;
    if(saved){saved=false;result=spare;}
    else {
      float x,y,r;
      do {x=(float)((double)(2.f*unit())-1.0);y=(float)((double)(2.f*unit())-1.0);float xx=x*x,yy=y*y;r=xx+yy;if(r>1.f || r==0.f)++rejected;}while(r>1.f || r==0.f);
      float logarithm=std::log(r);float scaled=-2.f*logarithm;float ratio=scaled/r;float factor=std::sqrt(ratio);
      spare=x*factor;saved=true;result=y*factor;
    }
    float product=result*1.f;return product+0.f;
  }
};
static void verify_rng(const float *a,size_t n){
  std::mt19937 engine{19937};std::normal_distribution<float> normal{0.f,1.f};Gaussian independent;
  for(size_t i=0;i<n;++i){float replay=normal(engine),derived=independent.next();expect(bits(a[i])==bits(replay),"full exact source std RNG replay");expect(bits(a[i])==bits(derived),"full independent MT/polar prescribed FP32 RNG");expect(std::isfinite(a[i]),"finite actual Gaussian input");}
  std::printf("RNG all=%zu exactsource+independentMT/Gaussian PASS engine_draws=%llu rejected_pairs=%llu (same host libm/stdlib contract, not portable normal bits)\n",n,(unsigned long long)independent.mt.calls,(unsigned long long)independent.rejected);
}
struct Accuracy {size_t differing=0,worse=0,ties=0;long double max_excess=0;};
static Accuracy validate(float *table,const float *a,const uint8_t *out,const uint8_t *ref,size_t n,bool report){
  Cells cells(table);Accuracy stats;
  for(size_t i=0;i<n;++i){
    uint8_t source=source_cpu(table,a[i]);
    expect(out[i]==source && ref[i]==source,"all actual source CPU/out/ref byte agreement");
    int interval=cells.rounded(a[i]);expect(out[i]==interval,"independent rounded FP32 interval classifier/index-even tie");
    int nearest=cells.nearest(a[i]);long double source_distance=std::fabs((long double)a[i]-table[out[i]]),best_distance=std::fabs((long double)a[i]-table[nearest]);
    long double excess=source_distance-best_distance;
    expect(excess>=0,"real nearest distance is minimum");
    if(out[i]!=nearest){
      ++stats.differing;if(excess>0)++stats.worse;else++stats.ties;
      if(report)std::printf("REAL_NEAREST_DIFFERENCE index=%zu x=%a bits=%08x source=%u nearest=%d source_code=%a nearest_code=%a excess=%.25Lg\n",i,(double)a[i],bits(a[i]),out[i],nearest,(double)table[out[i]],(double)table[nearest],excess);
    }
    if(excess>stats.max_excess)stats.max_excess=excess;
  }
  std::printf("source+rounded_classifier=PASS actual_values=%zu real_nearest_code_differences=%zu strictly_worse=%zu equal_distance_ties=%zu max_real_distance_excess=%.25Lg real_nearest_criterion=%s\n",n,stats.differing,stats.worse,stats.ties,stats.max_excess,stats.worse?"FAIL":"PASS");
  return stats;
}
static void fixtures(){
  MT known(5489);const uint32_t first[]={3499211612U,581869302U,3890346734U,3586334585U,545404204U};for(uint32_t x:first)expect(known.next()==x,"known MT19937 reference outputs");
  MT derived(19937);std::mt19937 library(19937);for(int i=0;i<10000;++i)expect(derived.next()==library(),"independent MT twist/tempering vs source");
  float *q=default_code();Cells cells(q);
  std::vector<float> probes;
  for(int i=0;i<256;++i){probes.push_back(q[i]);probes.push_back(std::nextafter(q[i],-INFINITY));probes.push_back(std::nextafter(q[i],INFINITY));}
  for(int i=0;i<255;++i){
    float m=cells.boundary[i];probes.push_back(m);probes.push_back(std::nextafter(m,-INFINITY));probes.push_back(std::nextafter(m,INFINITY));
    expect(quantize_one(q,m)==((i&1)?i+1:i),"EVERY source rounded midpoint tie prefers index-even");
    expect(quantize_one(q,std::nextafter(m,-INFINITY))==i,"controlled below midpoint");
    expect(quantize_one(q,std::nextafter(m,INFINITY))==i+1,"controlled above midpoint");
  }
  for(float x:{-100.f,-1.f,-0.f,0.f,1.f,100.f})probes.push_back(x);
  std::vector<uint8_t> out(probes.size()),ref(probes.size());for(size_t i=0;i<probes.size();++i)ref[i]=source_cpu(q,probes[i]);
  for(int repeat=0;repeat<3;++repeat){std::fill(out.begin(),out.end(),0xff);quantize_kernel(probes.size(),probes.data(),out.data(),q);Accuracy a=validate(q,probes.data(),out.data(),ref.data(),probes.size(),repeat==0);std::printf("CONTROLLED source-rounding counterexamples=%zu max_excess=%.25Lg (expected diagnostic, NOT ideal-nearest PASS)\n",a.worse,a.max_excess);}
  for(size_t n:{(size_t)1,2UL,127UL,255UL,256UL,257UL,511UL,512UL,513UL,1025UL}){
    std::vector<float> a(n);std::vector<uint8_t> o(n),r(n);initialize(n,a.data(),r.data(),q);verify_rng(a.data(),n);quantize_kernel(n,a.data(),o.data(),q);validate(q,a.data(),o.data(),r.data(),n,false);
  }
  float nan=std::numeric_limits<float>::quiet_NaN(),inf=std::numeric_limits<float>::infinity();
  expect(quantize_one(q,nan)==0 && source_cpu(q,nan)==0,"NaN follows all false comparisons to index0");
  expect(quantize_one(q,inf)==255 && quantize_one(q,-inf)==0,"Inf endpoint source saturation");
  // Custom invalid/degenerate tables are NOT silently sorted or repaired.
  float custom[256];
  for(int mode=0;mode<3;++mode){for(int i=0;i<256;++i)custom[i]=mode==0?1.f:mode==1?q[255-i]:nan;
    for(float x:{-2.f,0.f,2.f,nan,inf,-inf})expect(quantize_one(custom,x)==source_cpu(custom,x),"custom table branch source preservation, no nearest guarantee");}
  std::printf("singular NaN->0,+Inf->255,-Inf->0; custom constant/descending/NaN table source behavior retained; math-nearest domain only finite monotonic tables\n");
}
struct View {std::string file;size_t bytes;};
static void read_view(const std::string &root,const View &view,void *p,size_t bytes){expect(view.bytes==bytes,"actual field length");std::ifstream f(root+"/"+view.file,std::ios::binary);if(!f.read((char*)p,bytes)||f.peek()!=EOF)throw std::runtime_error("missing/truncated actual raw capture");}
static Accuracy capture(const std::string &root,const std::string &label,size_t n){
  std::ifstream meta(root+"/fields.tsv");if(!meta)throw std::runtime_error("missing actual capture descriptors");
  std::map<std::string,View> fields;std::string line;
  while(std::getline(meta,line)){std::istringstream in(line);std::string tag,field,file,proof;size_t bytes;if(!(in>>tag>>field>>file>>bytes>>proof))throw std::runtime_error("descriptor syntax");if(tag==label){expect(proof=="whole-actual-byte-equal"||proof=="full-actual-write","actual byte receipt");expect(!fields.count(field),"unique actual field");fields[field]={file,bytes};}}
  expect(fields.size()==4,"ALL actual A/out/ref/code fields");
  std::vector<float> a(n);std::vector<uint8_t> o(n),r(n);float q[256];
  read_view(root,fields.at("A"),a.data(),n*4);read_view(root,fields.at("out"),o.data(),n);read_view(root,fields.at("ref"),r.data(),n);read_view(root,fields.at("code"),q,1024);
  expect(std::memcmp(q,default_code(),1024)==0,"ALL256actual source codebook FP32 bits");
  verify_rng(a.data(),n);return validate(q,a.data(),o.data(),r.data(),n,true);
}
int main(int argc,char **argv){try{
  bool physical_failure=false;
  if(argc==1)fixtures();
  else if(argc==5 && std::string(argv[1])=="--capture"){
    char *end=nullptr;unsigned long long n=std::strtoull(argv[4],&end,10);if(end==argv[4]||*end||!n||n>SIZE_MAX/4)throw std::runtime_error("capture shape");
    Accuracy result=capture(argv[2],argv[3],(size_t)n);physical_failure=result.worse!=0;
  }else throw std::runtime_error("usage check [--capture DIR LABEL N]");
  std::printf("SOURCE_ROUNDED_%s assertions=%llu production_kernel_calls=%llu (fixture controlled real-nearest limitations separately reported)\n",physical_failure?"PASS_REAL_NEAREST_FAIL":"PASS",checks,(unsigned long long)physical_calls());
  return physical_failure?3:0;
}catch(const std::exception &e){std::fprintf(stderr,"FAIL %s checks=%llu\n",e.what(),checks);return 1;}}
