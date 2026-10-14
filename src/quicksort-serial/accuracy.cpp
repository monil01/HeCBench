#define main benchmark_main
#include "main.cpp"
#undef main

static unsigned long long checked = 0;

// Independent linear prefix-sum oracle, not production Blelloch or its helper.
static bool scan_checks() {
  for (uint width=2;width<=256;width*=2) for (uint pattern=0;pattern<5;++pattern) {
    uint lt[257],gt[257],a[257],b[257];
    uint sum_a=0,sum_b=0;
    for (uint lane=0;lane<width;++lane) {
      lt[lane]=pattern==0?0:pattern==1?(lane==width-1):pattern==2?1:(lane*17+pattern)%31;
      gt[lane]=(lane*7+pattern)%11;
      a[lane]=sum_a;b[lane]=sum_b;sum_a+=lt[lane];sum_b+=gt[lane];
    }
    a[width]=sum_a;b[width]=sum_b;
    uint x,y;partition_scan(lt,gt,width,x,y);
    if (x!=sum_a || y!=sum_b || !std::equal(a,a+width+1,lt) || !std::equal(b,b+width+1,gt)) return false;
    checked+=2*(width+1);
  }
  printf("PASS independent linear-prefix oracle vs every source scan slot/total, widths2..256\n");
  return true;
}

static uint cpu_median(uint a,uint b,uint c) {
  if (a>b) std::swap(a,b);
  if (b>c) std::swap(b,c);
  if (a>b) std::swap(a,b);
  return b;
}
// Actual source global partition phase vs independent contiguous-input CPU
// counts/linear prefix/scatter/parent bookkeeping. No production decode oracle.
static bool global_phase() {
  using T=uint;
  const uint total=4099;
  std::vector<T> storage(total,0xF1F1F1F1u),scratch(total,0xE2E2E2E2u);
  for (uint i=3;i<total-3;++i) storage[i]=(i*37)%101;
  for (uint i=1801;i<3601;++i) scratch[i]=(i*53)%137;
  std::vector<block_record<T>> blocks;
  std::vector<parent_record> parents;
  parents.emplace_back(3,1801,3,1801,2);
  parents.emplace_back(1801,3601,1801,3601,2);
  parents.emplace_back(3601,4096,3601,4096,0);
  for (uint i=0;i<3;++i) blocks.emplace_back(3+i*599,i==2?1801:3+(i+1)*599,50,1,0);
  for (uint i=0;i<3;++i) blocks.emplace_back(1801+i*600,1801+(i+1)*600,68,0,1);
  for (uint i=3601;i<4096;++i) storage[i]=42;
  blocks.emplace_back(3601,4096,42,1,2);
  std::vector<T> expected_d=storage,expected_dn=scratch;
  std::vector<parent_record> expected_parents=parents;
  std::vector<work_record<T>> output(blocks.size()*2),expected(output.size());
  for (size_t blockid=0;blockid<blocks.size();++blockid) {
    const auto &block=blocks[blockid];
    auto &p=expected_parents[block.parent];
    T *in=block.direction==1?expected_d.data():expected_dn.data();
    T *out=block.direction==1?expected_dn.data():expected_d.data();
    uint smaller[GQSORT_LOCAL_WORKGROUP_SIZE]={},larger[GQSORT_LOCAL_WORKGROUP_SIZE]={};
    for (uint i=block.start;i<block.end;++i) {
      uint lane=(i-block.start)%GQSORT_LOCAL_WORKGROUP_SIZE;
      smaller[lane]+=in[i]<block.pivot;larger[lane]+=in[i]>block.pivot;
    }
    uint a=0,b=0,lp[GQSORT_LOCAL_WORKGROUP_SIZE],gp[GQSORT_LOCAL_WORKGROUP_SIZE];
    for (uint lane=0;lane<GQSORT_LOCAL_WORKGROUP_SIZE;++lane) {lp[lane]=a;gp[lane]=b;a+=smaller[lane];b+=larger[lane];}
    uint low=p.sstart,high=p.send-b;p.sstart+=a;p.send-=b;
    for (uint i=block.start;i<block.end;++i) {
      uint lane=(i-block.start)%GQSORT_LOCAL_WORKGROUP_SIZE;
      if (in[i]<block.pivot) out[low+lp[lane]++]=in[i];
      if (in[i]>block.pivot) out[high+gp[lane]++]=in[i];
    }
    if (p.blockcount--==0) {
      for (uint i=p.sstart;i<p.send;++i) expected_d[i]=block.pivot;
      uint pivot1=block.pivot,pivot2=block.pivot;
      if (p.oldstart<p.sstart) pivot1=cpu_median(out[p.oldstart],out[(p.oldstart+p.sstart)/2],out[p.sstart-1]);
      if (p.send<p.oldend) pivot2=cpu_median(out[p.send],out[(p.oldend+p.send)/2],out[p.oldend-1]);
      expected[2*blockid]=work_record<T>(p.oldstart,p.sstart,pivot1,block.direction^1);
      expected[2*blockid+1]=work_record<T>(p.send,p.oldend,pivot2,block.direction^1);
    }
  }
  T *d=storage.data(),*dn=scratch.data();
  block_record<T> *blocksb=blocks.data();parent_record *parentsb=parents.data();
  work_record<T> *result=output.data();int blocks_size=blocks.size();
  #include "gqsort_kernel.h"
  if (storage!=expected_d || scratch!=expected_dn) return false;
  for (size_t i=0;i<parents.size();++i)
    if (memcmp(&parents[i],&expected_parents[i],sizeof(parent_record))) return false;
  for (size_t i=0;i<output.size();++i)
    if (output[i].start!=expected[i].start || output[i].end!=expected[i].end ||
        output[i].pivot!=expected[i].pivot || output[i].direction!=expected[i].direction) return false;
  checked+=total*2+parents.size()*5+output.size()*4;
  printf("PASS source global phase vs independent CPU linear scan/scatter/records, both directions, multiple parents/blocks, equal pivots and untouched guards\n");
  return true;
}

// No new templates: instantiate inherited source sorter for each original type.
#define CHECK_TYPE(TYPE) do { \
  using Value=TYPE; \
  const uint sizes[]={0,1,2,3,7,127,128,129,255,256,257,511,512,513,1727,1728,1729,3457,65539}; \
  for (uint n:sizes) for (int pattern=0;pattern<9;++pattern) { \
    std::vector<Value> input(n),expected; \
    for (uint i=0;i<n;++i) { \
      uint v=i+1; \
      if (pattern==1) v=n-i; \
      if (pattern==2) v=0; \
      if (pattern==3) v=7; \
      if (pattern==4) v=i%2; \
      if (pattern==5) v=(i*37)%103; \
      if (pattern==6) v=std::min(i,n-i); \
      if (pattern==7) v=i%3==0?16777215u:i%3; \
      if (pattern==8) v=(i%17==0)?0:(i%19==0?10000000u:42u); \
      input[i]=(Value)v; \
    } \
    if (pattern==0) std::shuffle(input.begin(),input.end(),std::mt19937(19937)); \
    expected=input;std::stable_sort(expected.begin(),expected.end()); \
    std::map<Value,long long> counts;for (Value x:input) ++counts[x]; \
    for (int repeat=0;repeat<2;++repeat) { \
      std::vector<Value> candidate(n+2,(Value)12345678),scratch(n+2,(Value)8765432); \
      std::copy(input.begin(),input.end(),candidate.begin()+1); \
      GPUQSort(n,candidate.data()+1,scratch.data()+1); \
      if (candidate.front()!=(Value)12345678 || candidate.back()!=(Value)12345678 || \
          scratch.front()!=(Value)8765432 || scratch.back()!=(Value)8765432 || \
          !std::equal(expected.begin(),expected.end(),candidate.begin()+1)) { \
        printf("FAIL type=%s n=%u pattern=%d repeat=%d\n",#TYPE,n,pattern,repeat);return false; \
      } \
      auto remaining=counts;for (uint i=0;i<n;++i) --remaining[candidate[i+1]]; \
      for (const auto &entry:remaining) if (entry.second) return false; \
      checked+=n; \
    } \
  } \
  printf("PASS %s stable-sort/full-frequency multiset, nine patterns,19 sizes, two fresh replays, all guards/tails\n",#TYPE); \
} while (0)
static bool sort_checks() {
  CHECK_TYPE(uint);CHECK_TYPE(float);CHECK_TYPE(double);
  // Execute actual inherited source CPU reference helper, never substituted
  // into production GPUQSort, and compare to unrelated stable ordering oracle.
  std::vector<uint> source(1031),expected;
  for (uint i=0;i<source.size();++i) source[i]=i+1;
  std::shuffle(source.begin(),source.end(),std::mt19937(19937));
  expected=source;std::stable_sort(expected.begin(),expected.end());
  quicksort(source.data(),0,source.size()-1);
  if (source!=expected) return false;
  checked+=source.size();
  printf("PASS actual source CPU recursive reference helper vs independent stable-sort\n");
  return true;
}

#define CHECK_THRESHOLD(TYPE) do { \
  using Value=TYPE; \
  for (uint n=0;n<=SORT_THRESHOLD;++n) { \
    std::vector<Value> input(SORT_THRESHOLD+8,(Value)1234567),out=input,temp(SORT_THRESHOLD); \
    for (uint i=0;i<n;++i) input[i+3]=(Value)(i%7==0? \
      (strcmp(#TYPE,"float")==0?16777215u:UINT_MAX):(i*67)%101); \
    std::vector<Value> expected(input.begin()+3,input.begin()+3+n); \
    std::stable_sort(expected.begin(),expected.end()); \
    sort_threshold(input.data(),out.data(),3,3+n,temp.data()); \
    if (!std::equal(expected.begin(),expected.end(),out.begin()+3)) return false; \
    for (uint i=0;i<3;++i) if (out[i]!=(Value)1234567) return false; \
    for (uint i=n+3;i<out.size();++i) if (out[i]!=(Value)1234567) return false; \
    checked+=n; \
  } \
  printf("PASS %s source threshold/bitonic every length0..%d, UINT_MAX/domain limits, sentinels/guards\n",#TYPE,SORT_THRESHOLD); \
} while (0)
static bool thresholds() {
  CHECK_THRESHOLD(uint);CHECK_THRESHOLD(float);CHECK_THRESHOLD(double);
  return true;
}

static bool local_phase() {
  using T=uint;
  std::vector<T> storage(2*QUICKSORT_BLOCK_SIZE+8,999999),scratch=storage,expected=storage;
  uint offsets[]={3,QUICKSORT_BLOCK_SIZE+5};
  work_record<T> records[2];
  for (uint block=0;block<2;++block) {
    records[block]=work_record<T>(offsets[block],offsets[block]+QUICKSORT_BLOCK_SIZE,0,block);
    for (uint i=0;i<QUICKSORT_BLOCK_SIZE;++i) {
      uint value=(i*71)%977;
      if (block) storage[offsets[block]+i]=value;else scratch[offsets[block]+i]=value;
      expected[offsets[block]+i]=value;
    }
    std::stable_sort(expected.begin()+offsets[block],expected.begin()+offsets[block]+QUICKSORT_BLOCK_SIZE);
  }
  T *d=storage.data(),*dn=scratch.data();work_record<T> *seqs=records;uint done_size=2;
  #include "lqsort_kernel.h"
  if (storage!=expected) return false;
  checked+=storage.size();
  printf("PASS source local stack/partition/bitonic phase, two blocks/both buffers/full block extent/guards\n");
  return true;
}

#define FULL_TYPE(TYPE) do { \
  using Value=TYPE;const uint n=2048*2048; \
  std::vector<Value> original(n),expected(n),candidate(n),scratch(n); \
  for (uint i=0;i<n;++i) original[i]=(Value)(i+1); \
  std::shuffle(original.begin(),original.end(),std::mt19937(19937)); \
  expected=original;std::stable_sort(expected.begin(),expected.end()); \
  for (int repeat=0;repeat<10;++repeat) { \
    candidate=original;std::fill(scratch.begin(),scratch.end(),(Value)0); \
    GPUQSort(n,candidate.data(),scratch.data()); \
    if (candidate!=expected) return 1; \
    std::vector<int> frequency(n+1); \
    for (Value v:original) ++frequency[(uint)v]; \
    for (Value v:candidate) {if (v<1 || v>n) return 1;--frequency[(uint)v];} \
    for (int count:frequency) if (count) return 1; \
    checked+=n; \
  } \
  printf("PASS full independent %s:10 actual fresh 4194304-element sorts, stable-sort and exact full multiset\n",#TYPE); \
} while (0)
int main(int argc,char **argv) {
  if (argc==2 && strcmp(argv[1],"--full")==0) {
    FULL_TYPE(uint);FULL_TYPE(float);FULL_TYPE(double);
  } else if (!scan_checks() || !global_phase() || !local_phase() || !thresholds() || !sort_checks()) return 1;
  printf("PASS independent quicksort accuracy checked=%llu\n",checked);
  return 0;
}
