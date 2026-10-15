// Independent validation only; production never calls these RNG/math routines.
#define main spnnz_benchmark_main
#include "main.cpp"
#undef main
#include <cmath>
#include <stdexcept>
#include <string>

static uint64_t checks=0;
static void require(bool ok,const char *what) {
  ++checks; if(!ok) throw std::runtime_error(what);
}
static uint32_t bits(float x) {uint32_t b;memcpy(&b,&x,4);return b;}
static void read_actual(FILE *f,void *p,size_t bytes) {
  require(fread(p,1,bytes,f)==bytes,"capture truncated");
}

// Equations for the actual host glibc2.39 default degree31/separation3 RNG.
// Written as a circular sequence, independently of libc's pointer implementation.
// Seed recurrence mod(2^31-1),310 warmups; additive recurrence mod2^32,
// output discards low bit. See README for primary-source provenance.
struct IndependentRand {
  uint32_t state[31];int cursor=0;
  IndependentRand() {
    state[0]=123;
    for(int i=1;i<31;++i) state[i]=(uint64_t(state[i-1])*16807)%2147483647;
    for(int i=0;i<310;++i) next();
  }
  uint32_t next() {
    int target=(cursor+3)%31;
    state[target]+=state[cursor];
    uint32_t value=state[target]>>1;
    cursor=(cursor+1)%31;return value;
  }
};
static uint64_t next48(uint64_t &state) {
  state=(state*25214903917ULL+11)&((1ULL<<48)-1);return state;
}
// Integer round-to-nearest-even construction of FP32(1+state/2^48).
static uint32_t value_bits(uint64_t state) {
  uint32_t fraction=state>>25;
  uint64_t tail=state&((1ULL<<25)-1);
  if(tail>(1ULL<<24) || (tail==(1ULL<<24) && (fraction&1))) ++fraction;
  return 0x3f800000U+fraction;
}
// Integer round-to-nearest-even construction of nonnegative FP32 integer rank.
static uint32_t rank_bits(uint32_t rank) {
  if(!rank) return 0;
  int exponent=0;uint32_t t=rank;
  while(t>1) {t>>=1;++exponent;}
  uint32_t mantissa;
  if(exponent<=23) mantissa=rank<<(23-exponent);
  else {
    int shift=exponent-23;
    mantissa=rank>>shift;
    uint32_t tail=rank&((1U<<shift)-1),half=1U<<(shift-1);
    if(tail>half || (tail==half && (mantissa&1))) ++mantissa;
  }
  return (uint32_t(exponent+127)<<23)+(mantissa-(1U<<23));
}
// Monotonic FP32 rank conversion implies one exact integer eligibility prefix.
// This independent validator models the FLOAT threshold, not exact-rank<nnz.
static uint32_t eligible_prefix(uint32_t cells,uint32_t requested) {
  uint32_t lo=0,hi=cells,threshold=rank_bits(requested);
  while(lo<hi) {
    uint32_t mid=lo+(hi-lo)/2;
    if(rank_bits(mid)<threshold) lo=mid+1;else hi=mid;
  }
  return lo;
}

static void fixtures() {
  IndependentRand rng;srand(123);
  uint64_t state=(123ULL<<16)|0x330e;srand48(123);
  for(int i=0;i<100000;++i) {
    require(rng.next()==(uint32_t)rand(),"independent rand recurrence");
    uint64_t z=next48(state);
    double native=drand48();
    require(native==std::ldexp((double)z,-48),"independent drand48 recurrence");
    require(value_bits(z)==bits((float)(native+1.)),"integer FP32 random-value rounding");
  }
  const uint32_t boundaries[]={1,2,16777216,16777218,17590850,33554432,1073741824};
  for(uint32_t base:boundaries) for(int offset=-128;offset<=128;++offset) {
    int64_t rank=(int64_t)base+offset;if(rank<0) continue;
    require(rank_bits(rank)==bits((float)rank),"FP32 rank ties-to-even boundary");
  }
  require(eligible_prefix(403286724,150616)==150616,"first standard rank eligibility");
  require(eligible_prefix(1721420100,17590850)==17590850,"second standard rank eligibility");
  require(eligible_prefix(20000000,16777217)==16777216,
          "source-intrinsic rounded-rank nnz discrepancy preserved");
  for(uint64_t z: {0ULL,1ULL,(1ULL<<24),(1ULL<<25)+(1ULL<<24),
                  (1ULL<<48)-(1ULL<<24),(1ULL<<48)-1})
    require(value_bits(z)==bits((float)(1.+std::ldexp((double)z,-48))),
            "random-value FP32 tie/upper rounding");
  // Exhaustive 1x1 through4x4 binary matrices, independent bit-mask popcounts.
  for(int n=1;n<=4;++n) {
    std::vector<float> a(n*n);std::vector<int> out(n);
    for(uint32_t mask=0;mask<(1U<<(n*n));++mask) {
      for(int i=0;i<n*n;++i) a[i]=(mask>>i)&1;
      int total=count_nnz_columns(a.data(),n,n,n,out),sum=0;
      for(int c=0;c<n;++c) {
        int expected=0;
        for(int b=c*n;b<(c+1)*n;++b) expected+=(mask>>b)&1;
        require(out[c]==expected,"exhaustive column mask");sum+=expected;
      }
      require(total==sum,"exhaustive total/conservation");
    }
  }
  // Different column counts and nonzero padding distinguish direction/layout.
  std::vector<float> padded={1,0,99,99, 0,2,99,99, 3,4,99,99};
  std::vector<int> out(3);
  require(count_nnz_columns(padded.data(),2,3,4,out)==4 &&
          out==std::vector<int>({1,1,2}),"column-major lda and padding fixture");
  std::vector<float> special={0.f,-0.f,std::numeric_limits<float>::infinity(),
    -std::numeric_limits<float>::infinity(),std::numeric_limits<float>::quiet_NaN(),
    std::numeric_limits<float>::denorm_min(),-1.f,2.f,0.f};out.resize(3);
  require(count_nnz_columns(special.data(),3,3,3,out)==6 &&
          out==std::vector<int>({1,3,2}),"scalar !=0 predicate edge fixture");
  // Tiny original initialization compared against independent integer shuffle.
  for(int n=1;n<=9;++n) for(int requested=0;requested<=n*n;++requested) {
    std::vector<float> actual(n*n);init_matrix(actual.data(),n,n,requested);
    std::vector<uint32_t> ranks(n*n);for(int i=0;i<n*n;++i) ranks[i]=i;
    IndependentRand r;uint64_t s=(123ULL<<16)|0x330e;
    for(int i=n*n;i>0;--i) {int j=r.next()%i;uint32_t tmp=ranks[i-1];ranks[i-1]=ranks[j];ranks[j]=tmp;}
    int actual_nnz=0;
    for(int i=0;i<n*n;++i) {
      uint32_t expected=ranks[i]<(uint32_t)requested ? value_bits(next48(s)):0;
      require(bits(actual[i])==expected,"tiny original init/RNG/layout");
      actual_nnz+=actual[i]!=0;
    }
    require(actual_nnz==requested,"tiny exact-rank support conservation");
  }
  printf("fixtures PASS checks=%llu\n",(unsigned long long)checks);
}

static void validate(const char *path) {
  FILE *f=fopen(path,"rb");require(f!=nullptr,"capture open");
  uint64_t h[5];read_actual(f,h,sizeof(h));
  require(h[0]==0x53504e4e5a303031ULL && h[1]>0 && h[1]==h[2] &&
          h[1]<=46340 && h[3]<=h[1]*h[2] && h[4]>0 && h[4]<=INT32_MAX,
          "capture header/domain");
  int64_t m=h[1],n=h[2],cells=m*n,requested=h[3];int repeat=h[4];
  std::vector<uint64_t> positions;std::vector<uint32_t> actual_bits;
  positions.reserve(requested);actual_bits.reserve(requested);
  std::vector<int> sparse_counts(n,0);
  while(true) {
    uint64_t index;read_actual(f,&index,8);
    if(index==(uint64_t)cells) break;
    require(index<(uint64_t)cells && (positions.empty() || index>positions.back()),
            "actual support unique/stable/in bounds");
    uint32_t b;read_actual(f,&b,4);require(b!=0,"lossless input encoding canonical");
    float value;memcpy(&value,&b,4);
    require(value>=1.f && value<=2.f,"original generated value interval (2 may round)");
    positions.push_back(index);actual_bits.push_back(b);++sparse_counts[index/n];
  }
  uint64_t stored;read_actual(f,&stored,8);
  require(stored==positions.size(),"actual encoded support record count");
  printf("capture input m=%ld n=%ld requested=%ld stored=%llu physical_calls=%d\n",
         m,n,requested,(unsigned long long)stored,repeat);fflush(stdout);

  // Exact original helper, unchanged bytes; then literal original native CPU
  // host count loop. This is source provenance, not a fabricated GPU kernel.
  std::vector<float> source(cells);init_matrix(source.data(),m,n,requested);
  std::vector<int> source_counts(m,0);int source_total=0;
  size_t pos=0;
  for(int64_t i=0;i<m;++i) {
    int count=0;
    for(int64_t j=0;j<n;++j) {
      uint64_t index=i*n+j;
      uint32_t actual=(pos<positions.size() && positions[pos]==index)?actual_bits[pos++]:0;
      require(bits(source[index])==actual,"every original-source actual input bit");
      if(source[index]!=0) ++count;
    }
    source_counts[i]=count;source_total+=count;
  }
  require(pos==positions.size(),"all source input records consumed");
  printf("original-source full input/count checks PASS cells=%ld\n",cells);fflush(stdout);

  // Independent integer-rank Fisher-Yates permutation and full host-RNG check.
  // Every rand output is compared, not rand()%3 or another distribution.
  std::vector<uint32_t> ranks(cells);
  for(int64_t i=0;i<cells;++i) ranks[i]=i;
  IndependentRand rng;srand(123);
  for(int64_t i=cells;i>0;--i) {
    uint32_t random=rng.next();require(random==(uint32_t)rand(),"every libc rand draw");
    int64_t j=random%i;
    uint32_t tmp=ranks[i-1];ranks[i-1]=ranks[j];ranks[j]=tmp;
  }
  uint32_t prefix=eligible_prefix(cells,requested);
  uint64_t state=(123ULL<<16)|0x330e;srand48(123);
  uint64_t rank_sum=0;uint32_t rank_xor=0;pos=0;
  for(int64_t i=0;i<cells;++i) {
    rank_sum+=ranks[i];rank_xor^=ranks[i];
    uint32_t expected=0;
    if(ranks[i]<prefix) {
      uint64_t z=next48(state);
      require(drand48()==std::ldexp((double)z,-48),"every libc drand48 draw");
      expected=value_bits(z);
    }
    uint32_t actual=(pos<positions.size() && positions[pos]==(uint64_t)i)?actual_bits[pos++]:0;
    require(actual==expected,"every independent rank/RNG/input FP32 bit");
  }
  uint32_t last=cells-1;
  uint32_t expected_xor=(last%4==0)?last:(last%4==1)?1:(last%4==2)?last+1:0;
  require(rank_sum==(uint64_t)cells*(cells-1)/2 && rank_xor==expected_xor,
          "permutation rank-sum/xor conservation");
  require(pos==positions.size() && positions.size()==prefix,
          "independent FP32 rank eligibility cardinality");
  printf("independent full input/RNG/rank checks PASS rand_draws=%ld drand48_draws=%u\n",
         cells,prefix);fflush(stdout);
  std::vector<uint32_t>().swap(ranks);std::vector<float>().swap(source);
  std::vector<int> out(n);int total;
  for(int rep=0;rep<repeat;++rep) {
    read_actual(f,&total,4);read_actual(f,out.data(),out.size()*sizeof(int));
    uint64_t sum=0;
    for(int i=0;i<n;++i) {
      require(out[i]==source_counts[i],"every actual output/sourceCPU count");
      require(out[i]==sparse_counts[i],"every actual output/independent sparse histogram");
      require(out[i]>=0 && out[i]<=m,"every actual count bounds");sum+=out[i];
    }
    require(total==source_total,"every actual sourceCPU total");
    require(sum==(uint64_t)total && sum==prefix,"every actual total conservation");
  }
  int native_correct;read_actual(f,&native_correct,4);
  require(native_correct==(source_total==requested),"actual native check outcome");
  require(fgetc(f)==EOF && !ferror(f),"complete capture EOF");fclose(f);
  printf("full PASS m=%ld n=%ld cells=%ld requested=%ld actual_nnz=%d calls=%d "
         "output_counts=%llu input_bits=source+independent_exact checks=%llu native_correct=%d\n",
         m,n,cells,requested,source_total,repeat,(unsigned long long)(n+1)*repeat,
         (unsigned long long)checks,native_correct);
}
int main(int argc,char **argv) {
  try {
    if(argc==2 && std::string(argv[1])=="--fixtures") {fixtures();return 0;}
    if(argc==3 && std::string(argv[1])=="--validate") {validate(argv[2]);return 0;}
    fprintf(stderr,"Usage: accuracy --fixtures | --validate CAPTURE\n");return 1;
  } catch(const std::exception &e) {
    fprintf(stderr,"accuracy FAIL: %s checks=%llu\n",e.what(),(unsigned long long)checks);return 3;
  }
}
