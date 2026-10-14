// Test-only: mathematical oracles and actual original CPU statistical helpers.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <vector>
#include <string>
#include <dlfcn.h>
#include "gpu_permutation_testing.cpp"

static unsigned long long checks=0;
static void require(bool ok,const char *what,int at=-1)
{
  ++checks;
  if(!ok) { fprintf(stderr,"FAIL %s at=%d checks=%llu\n",what,at,checks); exit(1); }
}
static void exact(double a,double b,const char *what,int at=-1)
{
  require((std::isnan(a)&&std::isnan(b)) || memcmp(&a,&b,sizeof a)==0,what,at);
}
static void math_close(double a,long double b,const char *what,int at=-1)
{
  require((std::isnan(a)&&std::isnan(b)) ||
          (std::isfinite(a)&&std::isfinite(b)&&fabsl(a-b)<=1e-3L*fmaxl(1,fabsl(b))),what,at);
}
static unsigned weight(uint8_t a)
{
  unsigned count=0;
  while(a) { count+=a%2; a/=2; }
  return count;
}
static void segments(const std::vector<uint8_t> &flags,double &number,double &maximum)
{
  std::vector<unsigned> lengths;
  unsigned n=1;
  for(size_t i=1;i<flags.size();++i) {
    if(flags[i]==flags[i-1]) ++n;
    else { lengths.push_back(n); n=1; }
  }
  // Source intentionally does NOT count unfinished last segment in maximum.
  number=lengths.size()+1;
  maximum=0;
  for(unsigned x:lengths) if(x>maximum) maximum=x;
}
static void math_statistics(const std::vector<uint8_t> &data,unsigned size,double *out)
{
  const size_t n=data.size();
  uint64_t histogram[256]={0}, total=0;
  for(uint8_t a:data) { ++histogram[a]; total+=a; }
  double mean=(double)total/n,median=.5;
  if(size!=1) {
    unsigned left=0,right=0; uint64_t cumulative=0;
    for(unsigned v=0;v<256;++v) {
      uint64_t next=cumulative+histogram[v];
      if(cumulative<=(n-1)/2 && next>(n-1)/2) left=v;
      if(cumulative<=n/2 && next>n/2) right=v;
      cumulative=next;
    }
    median=(left+right)/2.;
  }
  uint64_t prefix=0;
  long double excursion=0;
  for(size_t k=0;k<n;++k) {
    prefix+=data[k];
    long double value=fabsl((long double)prefix-(k+1)*(long double)mean);
    if(value>excursion) excursion=value;
  }
  out[0]=(double)excursion;
  std::vector<uint8_t> direction_data=data,collision_data=data;
  if(size==1) {
    direction_data.assign((n+7)/8,0); collision_data.assign((n+7)/8,0);
    for(size_t i=0;i<n/8;++i) {
      unsigned packed=0;
      for(unsigned bit=0;bit<8;++bit) { direction_data[i]+=data[8*i+bit]; packed=2*packed+(data[8*i+bit]&1); }
      collision_data[i]=(uint8_t)packed;
    }
    if(n%8) {
      unsigned packed=0;
      for(size_t bit=0;bit<n%8;++bit) {
        direction_data[n/8]+=data[n-bit-1];
        packed+=data[n-bit-1]*(1u<<(7+bit-n%8));
      }
      collision_data[n/8]=(uint8_t)packed;
    }
  }
  std::vector<uint8_t> flags;
  unsigned positives=0;
  for(size_t k=1;k<direction_data.size();++k) {
    uint8_t f=direction_data[k-1]<=direction_data[k];
    flags.push_back(f); positives+=f;
  }
  segments(flags,out[1],out[2]);
  out[3]=std::max((size_t)positives,direction_data.size()-positives); // source len, NOT len-1
  flags.clear();
  for(uint8_t a:data) flags.push_back(a>=median);
  segments(flags,out[4],out[5]);
  uint64_t sum=0,count=0,max_dist=0;
  for(size_t begin=0;begin<collision_data.size();) {
    size_t end=begin;
    bool seen[256]={false};
    while(end<collision_data.size() && !seen[collision_data[end]]) seen[collision_data[end++]]=true;
    if(end==collision_data.size()) break;
    uint64_t distance=end-begin;
    sum+=distance; ++count;
    if(distance>max_dist) max_dist=distance;
    begin=end+1; // duplicate ends source segment and is not reused
  }
  out[6]=(double)sum/count; out[7]=(double)max_dist;
  const unsigned lags[5]={1,2,8,16,32};
  for(unsigned t=0;t<5;++t) {
    uint64_t equal=0,products=0;
    for(size_t k=lags[t];k<direction_data.size();++k) {
      unsigned a=direction_data[k-lags[t]],b=direction_data[k];
      equal+=a==b; products+=a*b;
    }
    out[8+t]=(double)equal; out[13+t]=(double)products;
  }
}
static void source_statistics(std::vector<uint8_t> &data,unsigned size,double mean,double median,double *out)
{
  unsigned len=(unsigned)data.size();
  excursion_test(out,mean,data.data(),len);
  runs_based_on_median(out+4,out+5,median,data.data(),len);
  std::vector<uint8_t> directional=data,collision=data;
  if(size==1) {
    directional.assign((len+7)/8,0);collision.assign((len+7)/8,0);
    conversion1(directional.data(),data.data(),len); conversion2(collision.data(),data.data(),len);
  }
  directional_runs_and_number_of_inc_dec(out+1,out+2,out+3,directional.data(),(unsigned)directional.size());
  collision_test_statistic(out+6,out+7,collision.data(),size==1?8:size,(unsigned)collision.size());
  const unsigned lags[5]={1,2,8,16,32};
  for(unsigned t=0;t<5;++t)
    periodicity_covariance_test(out+8+t,out+13+t,directional.data(),(unsigned)directional.size(),lags[t]);
}
// Low32 LCG recurrence is independently sufficient: high63-state bits never
// affect returned low32 bits. Preserve source modulo j (not a uniform j+1).
static void mathematical_shuffle(std::vector<uint8_t> &data,unsigned lane)
{
  uint32_t state=0;
  for(uint8_t x:data) state+=x;
  state^=lane;
  for(size_t j=data.size()-1;j>0;--j) {
    state=state*(uint32_t)2806196910506780709ULL+1u;
    size_t pick=state%j;
    uint8_t temp=data[j];data[j]=data[pick];data[pick]=temp;
  }
}
static uint64_t rotate_math(uint64_t a,unsigned bits) { return (a<<bits)|(a>>(64-bits)); }
static uint64_t xoshiro_math(uint64_t *s)
{
  uint64_t answer=rotate_math(s[1]*5,7)*9;
  uint64_t a=s[0]^s[3]^s[1],b=s[1]^s[2]^s[0];
  uint64_t c=s[2]^s[0]^(s[1]<<17),d=rotate_math(s[3]^s[1],45);
  s[0]=a;s[1]=b;s[2]=c;s[3]=d;
  return answer;
}
static uint64_t source_range_math(uint64_t bound,uint64_t *s)
{
  uint64_t x=xoshiro_math(s);
  if(bound==UINT64_MAX) return x;
  uint64_t width=bound+1;
  for(;;) {
    __uint128_t product=(__uint128_t)x*width;
    // Actual source manual-limb ABI repeats word1 in m[1]; retain that quirk.
    uint64_t word=(uint64_t)(product>>32)&0xffffffffULL;
    uint64_t low=word*0x100000001ULL;
    if(low>=width || low>=(0x100000000ULL-width)%width) return (uint64_t)(product>>64);
    x=xoshiro_math(s);
  }
}
static void fy_math(std::vector<uint8_t> &data,uint64_t *state)
{
  for(size_t last=data.size()-1;last>0;--last) {
    size_t pick=(size_t)source_range_math(last,state);
    uint8_t temporary=data[pick];data[pick]=data[last];data[last]=temporary;
  }
}
typedef int (*Codec)(char *,unsigned *,char *,unsigned,int,int,int);
static Codec system_codec()
{
  static void *library=dlopen("libbz2.so.1.0",RTLD_NOW|RTLD_LOCAL);
  require(library!=nullptr,"independent system libbz2 available");
  void *symbol=dlsym(library,"BZ2_bzBuffToBuffCompress");
  require(symbol!=nullptr,"independent codec API");
  return reinterpret_cast<Codec>(symbol);
}
static std::string ascii_symbols(const std::vector<uint8_t> &data)
{
  std::string message;
  for(size_t k=0;k<data.size();++k) {
    if(k) message+=' ';
    message+=std::to_string((unsigned)data[k]);
  }
  return message;
}
static unsigned independent_compression(const std::vector<uint8_t> &data)
{
  std::string message=ascii_symbols(data);
  unsigned capacity=(unsigned)(message.size()*1.02)+601;
  std::vector<char> output(capacity);
  require(system_codec()(output.data(),&capacity,&message[0],(unsigned)message.size(),5,0,0)==BZ_OK,"independent compression");
  return capacity;
}
static void codec_fixture(const std::vector<uint8_t> &data,unsigned size)
{
  std::string message=ascii_symbols(data);
  unsigned n=(unsigned)(message.size()*1.02)+601,m=n;
  std::vector<char> a(n),b(n),decoded(message.size()+1);
  require(BZ2_bzBuffToBuffCompress(a.data(),&n,&message[0],(unsigned)message.size(),5,0,0)==BZ_OK,"bundled codec compress");
  require(system_codec()(b.data(),&m,&message[0],(unsigned)message.size(),5,0,0)==BZ_OK,"independent codec compress");
  require(n==m && memcmp(a.data(),b.data(),n)==0,"independent bzip bitstream exact");
  unsigned decoded_size=(unsigned)decoded.size();
  require(BZ2_bzBuffToBuffDecompress(decoded.data(),&decoded_size,a.data(),n,0,0)==BZ_OK,"codec decompression");
  require(decoded_size==message.size() && memcmp(decoded.data(),message.data(),decoded_size)==0,"codec roundtrip full symbols");
  uint32_t crc=0xffffffffu;
  for(unsigned char byte:message) {
    crc^=(uint32_t)byte<<24;
    for(unsigned bit=0;bit<8;++bit) crc=(crc<<1)^((crc&0x80000000u)?0x04c11db7u:0u);
  }
  crc=~crc;
  uint32_t encoded=((uint32_t)(uint8_t)a[10]<<24)|((uint32_t)(uint8_t)a[11]<<16)|
                   ((uint32_t)(uint8_t)a[12]<<8)|(uint8_t)a[13];
  require(a[0]=='B'&&a[1]=='Z'&&a[2]=='h'&&a[3]=='5'&&encoded==crc,"independent polynomial/block CRC");
  double statistic=0;compression(&statistic,data.data(),(unsigned)data.size(),size);
  exact(statistic,n,"actual compression statistic equals independent bitstream length");
  unsigned short_buffer=1;
  require(BZ2_bzBuffToBuffCompress(a.data(),&short_buffer,&message[0],(unsigned)message.size(),5,0,0)==BZ_OUTBUFF_FULL,"codec insufficient output failure");
}

static void fixtures()
{
  for(unsigned byte=0;byte<256;++byte)
    require(dev_hammingweight((uint8_t)byte)==weight((uint8_t)byte),"all byte population counts",byte);
  uint64_t a[4]={1,2,3,4},b[4]={1,2,3,4};
  const uint64_t ranges[]={0,1,2,31,255,1000000,UINT64_MAX,1ULL<<63};
  for(unsigned round=0;round<100;++round) for(uint64_t range:ranges) {
    require(randomRange64(range,a)==source_range_math(range,b),"xoshiro/manual-limb range ABI");
    require(memcmp(a,b,sizeof a)==0,"all xoshiro state words");
  }
  uint64_t source_seed[4],math_seed[4]; seed(source_seed);srand(123);
  for(unsigned k=0;k<4;++k) math_seed[k]=((uint64_t)rand()<<31)^(uint64_t)rand();
  require(memcmp(source_seed,math_seed,sizeof source_seed)==0,"source seed123 draws");
  for(unsigned size: {1u,4u,8u}) for(unsigned tail: {0u,1u,7u}) {
    const unsigned len=512+tail,N=15,blocks=3,threads=5;
    std::vector<uint8_t> original(len),shuffled((size_t)N*len+2,0xa5),packed((size_t)N*((len+7)/8)+2,0xa5);
    for(unsigned i=0;i<len;++i) original[i]=(uint8_t)(((i*37+i/7+19)^(i>>2))&((1u<<size)-1));
    double mean,median,baseline[19]={0},source[19]={0},math[19]={0};
    calculate_statistics(&mean,&median,original.data(),size,len);
    require(run_tests(baseline,mean,median,original.data(),size,len)==0,"original CPU all19tests");
    math_statistics(original,size,math);
    for(unsigned t=0;t<18;++t) math_close(baseline[t],math[t],"independent original statistical math",t);
    codec_fixture(original,size);
    if(size==1) binary_shuffling_kernel(shuffled.data()+1,packed.data()+1,original.data(),len,(len+7)/8,N,blocks,threads);
    else shuffling_kernel(shuffled.data()+1,original.data(),len,N,blocks,threads);
    require(shuffled.front()==0xa5&&shuffled.back()==0xa5,"shuffle guard bounds");
    require(packed.front()==0xa5&&packed.back()==0xa5,"packed tail bounds");
    uint32_t expected_counts[57]={0},actual[57]={0};
    for(unsigned lane=0;lane<N;++lane) {
      std::vector<uint8_t> expected=original; mathematical_shuffle(expected,lane);
      uint64_t histogram[256]={0},before[256]={0};
      for(unsigned i=0;i<len;++i) { require(shuffled[1+(size_t)i*N+lane]==expected[i],"every permutation sample",(int)i); ++histogram[expected[i]]; ++before[original[i]]; }
      require(memcmp(histogram,before,sizeof before)==0,"full permutation multiset");
      source_statistics(expected,size,mean,median,source);math_statistics(expected,size,math);
      for(unsigned t=0;t<18;++t) {
        math_close(source[t],math[t],"independent shuffled statistical math",t);
        double x=source[t],y=baseline[t];if(t==0) { x=(float)x;y=(float)y; }
        ++expected_counts[3*t+(x>y?0:x==y?1:2)];
      }
      if(size==1) {
        std::vector<uint8_t> bytes((len+7)/8);conversion2(bytes.data(),expected.data(),len);
        for(unsigned i=0;i<bytes.size();++i) require(packed[1+(size_t)i*N+lane]==bytes[i],"every binary packed byte/tail");
      }
    }
    if(size==1) binary_statistical_tests_kernel(actual,baseline,mean,median,shuffled.data()+1,packed.data()+1,size,len,(len+7)/8,N,blocks,threads);
    else statistical_tests_kernel(actual,baseline,mean,median,shuffled.data()+1,size,len,N,blocks,threads);
    for(unsigned t=0;t<57;++t) require(actual[t]==expected_counts[t],"ALL logical lane/group rank counts",t);
    std::vector<uint8_t> fy=original,fy_expected=original;
    uint64_t s[4]={1,2,3,4},m[4]={1,2,3,4};
    for(unsigned repeat=0;repeat<3;++repeat) {
      FYshuffle(fy.data(),len,s);fy_math(fy_expected,m);
      require(fy==fy_expected&&memcmp(s,m,sizeof s)==0,"all FY states/samples without reinitializing");
    }
  }
  // Known source-statistic limits, including deliberately omitted final runs.
  for(unsigned kind=0;kind<3;++kind) {
    std::vector<uint8_t> data(64);
    for(unsigned k=0;k<data.size();++k) data[k]=kind==0?7:kind==1?(uint8_t)k:(uint8_t)(k%2);
    double mean,median,source[19]={0},expected[19]={0};
    calculate_statistics(&mean,&median,data.data(),8,(unsigned)data.size());
    source_statistics(data,8,mean,median,source);math_statistics(data,8,expected);
    for(unsigned t=0;t<18;++t) math_close(source[t],expected[t],"known constant/ramp/alternating statistics",t);
    if(kind==0) require(source[1]==1&&source[2]==0&&source[5]==0,"source final-run omission limit retained");
    if(kind==1) require(std::isnan(source[6]),"source no-collision NaN retained (not finite accuracy)");
  }
  // Exercise actual driver batch exhaustion/ceil overshoot and early stop.
  std::vector<uint8_t> data(512);for(unsigned k=0;k<data.size();++k) data[k]=(uint8_t)(k%16);
  double artificial[19],seconds=0;for(double &x:artificial) x=-1e100;
  uint32_t counters[57]={0};
  require(!gpu_permutation_testing(&seconds,counters,artificial,7.5,7.5,data.data(),8,512,15,3,5),"source exhaustion returns non-IID");
  for(unsigned t=0;t<18;++t)
    require(counters[3*t]==10005&&counters[3*t+1]==0&&counters[3*t+2]==0,"all batches physically recomputed including ceil overshoot",t);
  for(unsigned t=0;t<18;++t) { counters[3*t]=6;counters[3*t+1]=0;counters[3*t+2]=6; }
  require(gpu_permutation_testing(&seconds,counters,artificial,7.5,7.5,data.data(),8,512,15,3,5),"source earliest complete-batch stop");
  for(unsigned t=0;t<18;++t) require(counters[3*t]+counters[3*t+1]+counters[3*t+2]==27,"not skipped or repeated first accepted batch",t);
  require(!gpu_permutation_testing(&seconds,counters,artificial,7.5,7.5,data.data(),8,512,0,3,5),"invalid dimensions fail before division");
  printf("LIMIT source omitted-final-run/no-collision-NaN and RNG quirks retained; no generic NIST/uniformity claim\n");
  printf("PASS %llu independent math/permutation/alllane/codec/RNG/tail checks\n",checks);
}

// Full authentic standard source-CPU expectation. No production kernel calls:
// contiguous original source host statistics, independent low32 shuffle/math
// and independent system codec. Preserve EVERY actual batch and stopping rule.
static int full_reference(const char *path)
{
  unsigned size=1,len=NUMBER_OF_SAMPLES,N=PARALLELISM,blocks=BLOCK,threads=THREAD;
  bool verbose=false;
  require(input_by_user(&size,&len,&N,&blocks,&threads,&verbose,path)==0,"authentic standard input");
  require(size==8&&len==1000000&&N==2500&&blocks==10&&threads==250,"original standard dimensions");
  std::vector<uint8_t> original(len);
  require(read_data_from_file(original.data(),size,len,path)==0,"all original samples");
  double mean,median,baseline[19]={0},independent[19]={0};uint32_t counts[57]={0};
  calculate_statistics(&mean,&median,original.data(),size,len);
  source_statistics(original,size,mean,median,baseline);
  math_statistics(original,size,independent);
  for(unsigned t=0;t<18;++t) math_close(baseline[t],independent[t],"full authentic input independent statistics",t);
  baseline[18]=independent_compression(original);
  printf("Start the permutation testing. \nPerforming 19 statistical tests on the original data. \n");
  print_original_test_statistics(baseline);
  printf("Performing 10,000 iterations(shuffling + 18 statistical tests) in parallel on the GPU. \n");
  bool iid=false;
  for(unsigned batch=0;batch<(10000+N-1)/N;++batch) {
    for(unsigned lane=0;lane<N;++lane) {
      std::vector<uint8_t> data=original; mathematical_shuffle(data,lane);
      double result[19]={0};source_statistics(data,size,mean,median,result);
      for(unsigned t=0;t<18;++t) {
        double x=result[t],y=baseline[t];if(t==0) {x=(float)x;y=(float)y;}
        ++counts[3*t+(x>y?0:x==y?1:2)];
      }
      if((lane+1)%250==0) { fprintf(stderr,"REFERENCE batch=%u all-source lanes=%u/%u\n",batch+1,lane+1,N);fflush(stderr); }
    }
    unsigned passing=0;
    for(unsigned t=0;t<18;++t) passing+=(counts[3*t]+counts[3*t+1]>5)&&(counts[3*t+1]+counts[3*t+2]>5);
    iid=passing==18;
    fprintf(stderr,"REFERENCE batch=%u passing=%u/18\n",batch+1,passing);
    if(iid) break;
  }
  if(iid) {
    printf("Performing 10,000 iterations(shuffling + compression test) in serial on the CPU. \n");
    uint64_t state[4];srand(123);for(unsigned k=0;k<4;++k) state[k]=((uint64_t)rand()<<31)^(uint64_t)rand();
    std::vector<uint8_t> data=original;
    bool active=true;iid=false;
    for(unsigned iteration=0;iteration<10000;++iteration) {
      if(active) {
        fy_math(data,state);double value=independent_compression(data);
        ++counts[54+(value>baseline[18]?0:value==baseline[18]?1:2)];
        if(counts[54]+counts[55]>5 && counts[55]+counts[56]>5) active=false;
      } else iid=true; // original toggles IID only on a subsequent loop iteration
    }
  } else printf("No need to perform 10,000 compression tests on the CPU. \n");
  printf("End the permutation testing. \n\n");print_counters(counts);
  printf(iid?"==> Assume that the noise source outputs are IID! \n":"==> Reject the IID assumption! \n");
  fprintf(stderr,"PASS full actual source-CPU reference; all57counts/19statistics/stopping; checks=%llu\n",checks);
  return 0;
}
int main(int argc,char **argv)
{
  if(argc==3&&strcmp(argv[1],"--reference")==0) return full_reference(argv[2]);
  fixtures();return 0;
}
