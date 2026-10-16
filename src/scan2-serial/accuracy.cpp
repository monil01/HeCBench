// Independent mathematical recurrence, not a call to the production tree.
#include "scan.h"
#include <limits>
#include <stdexcept>
#include <iomanip>
#include <cstdio>
#include <cstdint>
#include <cfloat>

static unsigned long long checked=0;
static void equal(const std::vector<float> &a,const std::vector<float> &b) {
  if(a.size()!=b.size()) throw std::runtime_error("shape mismatch");
  for(unsigned i=0;i<a.size();++i) {
    ++checked;
    if(!std::isfinite(a[i]) || std::memcmp(&a[i],&b[i],sizeof(float)))
      throw std::runtime_error("FP32 bit mismatch at "+std::to_string(i));
  }
}
static float roundedAdd(float a,float b) {
  // Binary64 exactly represents the sum of two finite binary32 operands here.
  return static_cast<float>(static_cast<double>(a)+static_cast<double>(b));
}
static void oracle(unsigned steps,unsigned size,const float *input,
                   std::vector<float> &out,std::vector<float> *sums) {
  std::vector<float> v(size);
  for(unsigned base=0;base<out.size();base+=size) {
    for(unsigned j=0;j<size;++j) v[j]=input[base+j];
    // Descending updates read only the previous stride's values.
    for(unsigned distance=1;distance<steps;distance*=2)
      for(unsigned j=size;j-->distance;) v[j]=roundedAdd(v[j-distance],v[j]);
    if(sums) (*sums)[base/size]=v.back();
    out[base]=0;
    for(unsigned j=1;j<size;++j) out[base+j]=v[j-1];
  }
}
static void caseCheck(unsigned n,unsigned block,bool random) {
  ScanBuffers actual(n,block);
  std::vector<float> input(n);
  if(random) fillRandom<float>(input.data(),n,1,0,255);
  else for(unsigned i=0;i<n;++i)
    input[i]=(i%7==0?1048576.f:(i%7==1?-1048576.f:(i%3==0?.03125f:-.125f)));
  // Construct hierarchy independently using exponent products, not constructor.
  unsigned passes=0;
  unsigned long long power=block;
  while(power<n) { ++passes; power*=block; }
  if(passes!=actual.output.size()) throw std::runtime_error("pass count");
  std::vector<std::vector<float>> out(passes),sums(passes);
  unsigned len=n;
  for(unsigned p=0;p<passes;++p) {
    out[p].resize(len); sums[p].resize(len/block);
    oracle(block,block,p?sums[p-1].data():input.data(),out[p],&sums[p]);
    bScan(block,len,p?actual.sums[p-1].data():input.data(),actual.output[p].data(),
          actual.sums[p].data(),actual.work.data(),actual.cache.data());
    equal(actual.output[p],out[p]); equal(actual.sums[p],sums[p]);
    len/=block;
  }
  std::vector<float> top(len);
  oracle(block,len,sums.back().data(),top,nullptr);
  pScan(block,len,actual.sums.back().data(),actual.temp.data(),
        actual.work.data(),actual.cache.data());
  equal(actual.temp,top);
  for(unsigned p=passes;p-->0;) {
    const auto &add=p+1==passes?top:out[p+1];
    for(unsigned j=0;j<out[p].size();++j)
      out[p][j]=roundedAdd(out[p][j],add[j/block]);
    bAddition(block,actual.output[p].size(),
              p+1==passes?actual.temp.data():actual.output[p+1].data(),
              actual.output[p].data());
    equal(actual.output[p],out[p]);
  }
  // Separate exact-real prefix, independent of the hierarchical oracle.
  // Only cases with a complete top scan assert a full mathematical prefix.
  if(len<=block) {
    double prefix=0,maxError=0;
    unsigned depth=0;
    for(unsigned v=n;v>1;v/=2) ++depth;
    depth+=passes; // at most log2(n) tree edges plus hierarchy additions
    double unit=std::numeric_limits<float>::epsilon()/2.0;
    double gamma=depth*unit/(1-depth*unit);
    for(unsigned i=0;i<n;++i) {
      double error=std::fabs(static_cast<double>(actual.output[0][i])-prefix);
      if(error>maxError) maxError=error;
      // Positive-input standard forward-error bound gamma_depth * exact sum.
      // No alteration of the source comparator or its .001 tolerance.
      double bound=gamma*std::fabs(prefix);
      if(random && error>bound) throw std::runtime_error("real prefix bound");
      prefix+=input[i];
    }
    std::cout<<"math n="<<n<<" block="<<block<<" max_abs_error="<<maxError<<"\n";
  }
  actual.run(input.data()); equal(actual.output[0],out[0]);
  if(random && n==33554432) {
    float left=0,error=0,norm=0;
    for(unsigned i=1;i<n;++i) {
      left=roundedAdd(input[i-1],left);
      float d=static_cast<float>(static_cast<double>(out[0][i])-left);
      float square=static_cast<float>(static_cast<double>(d)*d);
      float refSquare=static_cast<float>(static_cast<double>(out[0][i])*out[0][i]);
      error=roundedAdd(error,square); norm=roundedAdd(norm,refSquare);
    }
    float ratio=std::sqrt(error)/std::sqrt(norm);
    if(!std::isfinite(ratio)) throw std::runtime_error("native norm nonfinite");
    std::cout<<std::setprecision(9)<<"independent native FP32 norm ratio="<<ratio
             <<" threshold=0.001 result="<<(ratio<.001f?"PASS":"FAIL")<<"\n";
    if(ratio>=.001f) throw std::runtime_error("native norm FAIL");
  }
  std::cout<<"stages n="<<n<<" block="<<block<<" passes="<<passes<<" top="<<len<<" exact\n";
}
static void require(bool yes,const char* why) {
  if(!yes)throw std::runtime_error(why);
}
struct IndependentRng {
  uint32_t ring[344];uint64_t pos=344;
  explicit IndependentRng(unsigned seed){ring[0]=seed;for(int i=1;i<31;++i)ring[i]=16807ULL*ring[i-1]%2147483647;for(int i=31;i<34;++i)ring[i]=ring[i-31];for(int i=34;i<344;++i)ring[i]=ring[i-31]+ring[i-3];}
  unsigned next(){uint32_t v=ring[(pos-31)%344]+ring[(pos-3)%344];ring[pos%344]=v;++pos;return v>>1;}
};
static float rng_projection(unsigned r){
  unsigned shift=0;while((r>>shift)>=16777216u)++shift;unsigned q=r>>shift;
  if(shift){unsigned low=r&((1u<<shift)-1),half=1u<<(shift-1);if(low>half||(low==half&&(q&1)))++q;}
  return std::ldexp(float(q),int(shift)-23);
}
static void read(FILE*f,void*p,size_t size){require(std::fread(p,1,size,f)==size,"truncated actual capture");}
static void actual_capture(const char*path){
  static_assert(sizeof(float)==4 && LDBL_MANT_DIG>=64,"FP32 and exact wide dyadic accumulator");
  FILE*f=std::fopen(path,"rb");require(f,"actual capture open");
  try{
    uint64_t h[7];read(f,h,sizeof(h));
    require(h[0]==0x53434e32&&h[1]==1&&h[2]>=4&&h[2]<=(1u<<30)&&!(h[2]&(h[2]-1))&&h[3]>=2&&h[3]<=h[2]/2&&!(h[3]&(h[3]-1))&&h[4]>0&&h[4]<=INT32_MAX&&h[6]==4,"actual original shape/format domain");
    unsigned n=h[2],block=h[3],passes=0;uint64_t power=block;
    while(power<n){++passes;power*=block;}
    require(h[5]==passes&&passes>0,"independent hierarchy count");
    std::vector<float> input(n),reference(n),cpu(n);
    read(f,input.data(),n*4ull);read(f,reference.data(),n*4ull);
    IndependentRng known(1);require(known.next()==1804289383,"known glibc seed1");IndependentRng rng(123);
    for(unsigned i=0;i<n;++i){float expected=rng_projection(rng.next());require(!std::memcmp(&input[i],&expected,4),"ALL actual independent RNG/IEEE input");}
    for(unsigned i=1;i<n;++i)cpu[i]=roundedAdd(input[i-1],cpu[i-1]);
    equal(reference,cpu);
    std::vector<std::vector<float>> expected(passes),sums(passes),observed(passes),actual_sums(passes);
    unsigned length=n;
    for(unsigned p=0;p<passes;++p){
      expected[p].resize(length);sums[p].resize(length/block);observed[p].resize(length);actual_sums[p].resize(length/block);
      oracle(block,block,p?sums[p-1].data():input.data(),expected[p],&sums[p]);
      read(f,observed[p].data(),length*4ull);read(f,actual_sums[p].data(),sums[p].size()*4ull);equal(actual_sums[p],sums[p]);length/=block;
    }
    std::vector<float> top(length),actual_top(length);oracle(block,length,sums.back().data(),top,nullptr);read(f,actual_top.data(),length*4ull);equal(actual_top,top);
    for(unsigned p=passes;p-->0;){const auto&offsets=p+1==passes?top:expected[p+1];for(unsigned j=0;j<expected[p].size();++j)expected[p][j]=roundedAdd(expected[p][j],offsets[j/block]);equal(observed[p],expected[p]);}
    require(std::fgetc(f)==EOF&&!std::ferror(f),"exact actual EOF");int close_status=std::fclose(f);f=nullptr;require(close_status==0,"actual close");
    require(compare<float>(observed[0].data(),cpu.data(),n,.001f),"unchanged original left-fold native comparator");
    require(length<=block,"complete mathematical top prefix");
    unsigned depth=passes;for(unsigned v=n;v>1;v/=2)++depth;
    long double unit=std::ldexp(1.L,-24),gamma=depth*unit/(1-depth*unit),prefix=0,max_error=0;
    for(unsigned i=0;i<n;++i){long double error=std::fabs(static_cast<long double>(observed[0][i])-prefix);max_error=std::max(max_error,error);require(error<=gamma*prefix,"EVERY actual exact-real positive-prefix forward-error bound");prefix+=input[i];}
    std::cout<<"PASS ALL actual input/reference/hierarchy/sums/top source-FP32 operator and independent real-prefix/RNG n="<<n<<" passes="<<passes<<" repeats="<<h[4]<<" max_math_abs="<<max_error<<" checks="<<checked<<'\n';
  }catch(...){if(f)std::fclose(f);throw;}
}
int main(int argc,char **argv) {
  try {
    if(argc==3&&!std::strcmp(argv[1],"--capture")){actual_capture(argv[2]);return 0;}
    for(unsigned n: {4u,8u,16u,32u,256u,512u,1024u,8192u})
      for(unsigned b: {2u,4u,16u,256u})
        if(b<=n/2) { caseCheck(n,b,true); caseCheck(n,b,false); }
    // Explicit source partial-window pScan: 512 values, strides below256.
    std::vector<float> input(512,1),out(512),expected(512),work(512),cache(512);
    oracle(256,512,input.data(),expected,nullptr);
    pScan(256,512,input.data(),out.data(),work.data(),cache.data());
    equal(out,expected);
    if(out[511]!=256.f) throw std::runtime_error("partial window changed");
    float zeros[4]={0,0,0,0},values[4]={0,1,2,3};
    if(compare<float>(zeros,zeros,4,.001f)) throw std::runtime_error("zero norm");
    for(float invalid:{std::numeric_limits<float>::infinity(),std::numeric_limits<float>::quiet_NaN()}) {
      values[2]=invalid;
      if(compare<float>(values,zeros,4,.001f)) throw std::runtime_error("nonfinite");
    }
    float huge[4]={0,1e30f,1e30f,1e30f};
    if(compare<float>(huge,huge,4,.001f)) throw std::runtime_error("overflow norm");
    if(argc==1 || std::strcmp(argv[1],"--small"))
      caseCheck(33554432,256,true);
    std::cout<<"PASS independent FP32 stage entries="<<checked<<"\n";
  } catch(const std::exception &e) {
    std::cerr<<"FAIL "<<e.what()<<'\n'; return 1;
  }
}
