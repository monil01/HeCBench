// Independent bucket/rank mathematics, complete source-phase arrays and raw
// bit-multiset/order oracles. No comparison sort participates in hybrid work.
#include "bucketsort.h"
#include "mergesort.h"
#include <algorithm>
#include <vector>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <cmath>
#include <stdexcept>
#include <string>

void sourceCalcPivotPoints(float*,int,int,int,float,float,float*,float);
float4 sourceSortElem(float4);
void sourceMergePhase(float4*,float4*,int*,int,int,int,int);
float4* sourceRunMergeSort(int,int,float4*,float4*,int*,int*,unsigned*);

static void require(bool ok,const char* message) {if(!ok)throw std::runtime_error(message);}
static uint32_t bits(float value) {uint32_t result;std::memcpy(&result,&value,4);return result;}
static int uintCompare(const void* x,const void* y) {
  uint32_t a=*static_cast<const uint32_t*>(x),b=*static_cast<const uint32_t*>(y);
  return (a>b)-(a<b);
}
static void checkSortedMultiset(const float* before,const float* after,size_t n) {
  std::vector<uint32_t> a(n),b(n);
  for(size_t i=0;i<n;++i) {
    require(std::isfinite(after[i]),"nonfinite hybrid output");
    if(i)require(after[i-1]<=after[i],"hybrid output order");
    a[i]=bits(before[i]);b[i]=bits(after[i]);
  }
  std::qsort(a.data(),n,4,uintCompare);std::qsort(b.data(),n,4,uintCompare);
  require(a==b,"raw FP32 multiset (including signed zero)");
}
static int independentBin(float value,const float* pivots) {
  int first=0,last=DIVISIONS-1;
  while(first<last) {int mid=(first+last)/2;if(value<pivots[mid])last=mid;else first=mid+1;}
  return first;
}
static void fixtureRun(std::vector<float> values) {
  const int n=values.size();std::vector<float> input(n+4096),output(n+4096);
  std::copy(values.begin(),values.end(),input.begin());
  const auto domain=std::minmax_element(values.begin(),values.end());
  int sizes[DIVISIONS],nulls[DIVISIONS];unsigned original[DIVISIONS+1];
  bucketSort(input.data(),output.data(),n,sizes,nulls,*domain.first,*domain.second,original);
  int padded=0;for(int i=0;i<DIVISIONS;++i)padded+=sizes[i]*4;
  float* result=reinterpret_cast<float*>(runMergeSort(padded,DIVISIONS,
    reinterpret_cast<float4*>(output.data()),reinterpret_cast<float4*>(input.data()),sizes,nulls,original));
  checkSortedMultiset(values.data(),result,n);
}
static void fixtures() {
  unsigned cases=0;
  for(int n:{1,2,3,4,5,7,31,32,33,127,128,129,4095,4096,4097,8193})for(int mode=0;mode<8;++mode) {
    std::vector<float> values(n);uint32_t random=123456789;
    for(int i=0;i<n;++i) {
      random=random*1664525u+1013904223u;
      values[i]=mode==0?0.f:mode==1?-3.f:mode==2?float(i):mode==3?float(n-i):
        mode==4?float(int(random%19)-9):mode==5?(i%2?-0.f:0.f):
        mode==6?float(int(random%10000)-5000)*1e15f:
        i==0?0.f:i==n-1?1.f:std::nextafter(1.f,0.f);
    }
    fixtureRun(values);++cases;
  }
  // Network truth table, independently sorted by tiny insertion oracle, with
  // raw signed-zero multiset checked separately (numeric equality is not enough).
  for(int code=0;code<256;++code) {
    float input[4];int value=code;
    for(int i=0;i<4;++i){input[i]=float(value%4-2);value/=4;}
    float4 r=sortElem({input[0],input[1],input[2],input[3]});
    const float output[4]={r.x,r.y,r.z,r.w};checkSortedMultiset(input,output,4);
  }
  unsigned histogram[1024]={};const float endpoint[3]={0.f,.5f,1.f};
  histogram1024(histogram,endpoint,3,0,1);
  require(histogram[0]==2&&histogram[512]==1,"source histogram endpoint wrap");
  float pivots[DIVISIONS];for(int i=0;i<DIVISIONS;++i)pivots[i]=float(i/3);
  for(float value:{-1.f,0.f,1.f,100.f,340.f,500.f})
    require(bucketIndex(value,pivots)==independentBin(value,pivots),"binary split rank math");
  unsigned rejected=0;int size[DIVISIONS],nulls[DIVISIONS];unsigned original[DIVISIONS+1];float a[4100]={};
  try {bucketSort(a,a,0,size,nulls,0,1,original);}catch(const std::invalid_argument&){++rejected;}
  try {histogram1024(histogram,endpoint,3,1,0);}catch(const std::invalid_argument&){++rejected;}
  float nonfinite[1]={NAN};try {histogram1024(histogram,nonfinite,1,0,1);}
  catch(const std::invalid_argument&){++rejected;}
  require(rejected==3,"negative helper guards");
  printf("PASS independent FP32 order/bit-multiset/bucket/rank/padding/network math: %u distributions,256 networks,endpoint/guards\n",cases);
}
static std::vector<float> readRaw(const char* path) {
  FILE* file=std::fopen(path,"rb");require(file,"raw input open");
  require(!std::fseek(file,0,SEEK_END),"raw seek");long bytes=std::ftell(file);
  require(bytes>0&&bytes%4==0,"raw shape");std::rewind(file);
  std::vector<float> data(size_t(bytes)/4);
  bool ok=std::fread(data.data(),4,data.size(),file)==data.size();std::fclose(file);require(ok,"raw read");return data;
}
static void full(const char* inputPath,const char* resultPath) {
  auto values=readRaw(inputPath),standard=readRaw(resultPath);
  require(values.size()==50000000&&standard.size()==values.size(),"original standard shape");
  const int n=values.size(),blocks=(n-1)/(BUCKET_THREAD_N*BUCKET_BAND)+1;
  auto domain=std::minmax_element(values.begin(),values.end());float minimum=*domain.first,maximum=*domain.second;
  std::vector<unsigned> histogram(1024,0),expectedHistogram(1024,0);
  histogram1024(histogram.data(),values.data(),n,minimum,maximum);
  for(float value:values)++expectedHistogram[unsigned(((value-minimum)/(maximum-minimum))*1024)&1023];
  require(histogram==expectedHistogram,"full source histogram");
  std::vector<float> h(1024),hSource(1024),pivots(1024),sourcePivots(1024);
  for(int i=0;i<1024;++i)h[i]=hSource[i]=float(histogram[i]);
  calcPivotPoints(h.data(),1024,n,1024,minimum,maximum,pivots.data(),(maximum-minimum)/1024.f);
  sourceCalcPivotPoints(hSource.data(),1024,n,1024,minimum,maximum,sourcePivots.data(),(maximum-minimum)/1024.f);
  require(std::memcmp(pivots.data(),sourcePivots.data(),4096)==0,"unchanged original CPU FP32 pivots");
  printf("PASS full50m histogram and unchanged source FP32 pivot arrays\n");fflush(stdout);
  std::vector<int> indices(n),expectedIndices(n);
  std::vector<unsigned> prefix(size_t(blocks)*1024),expectedPrefix(prefix.size()),counts(1024);
  bucketCount(values.data(),indices.data(),prefix.data(),pivots.data(),n);
  // Independent rank formula = population of earlier lanes in same group/bin
  // plus ordinal within this lane. Iteration-major traversal, unlike producer's
  // lane-major atomic linearization; no production call or circular comparison.
  const int lanes=BUCKET_THREAD_N,stride=blocks*lanes;
  for(int group=0;group<blocks;++group) {
    std::vector<unsigned> population(lanes*1024,0),less(lanes*1024),seen(lanes*1024,0);
    for(int step=0;;++step) {
      int base=group*lanes+step*stride;if(base>=n)break;
      for(int lane=0;lane<lanes&&base+lane<n;++lane)
        ++population[lane*1024+independentBin(values[base+lane],pivots.data())];
    }
    for(int bin=0;bin<1024;++bin) {
      unsigned total=0;
      for(int lane=0;lane<lanes;++lane){less[lane*1024+bin]=total;total+=population[lane*1024+bin];}
      expectedPrefix[group*1024+bin]=total;
    }
    for(int step=0;;++step) {
      int base=group*lanes+step*stride;if(base>=n)break;
      for(int lane=0;lane<lanes&&base+lane<n;++lane) {
        int bin=independentBin(values[base+lane],pivots.data()),slot=lane*1024+bin;
        unsigned rank=less[slot]+seen[slot]++;
        expectedIndices[base+lane]=int((rank<<10)+bin);
      }
    }
  }
  require(indices==expectedIndices&&prefix==expectedPrefix,"all50m encoded bucket/rank and block counts");
  // Release independent ranks before full merge buffers, no production caching.
  std::vector<int>().swap(expectedIndices);
  bucketPrefix(prefix.data(),counts.data(),blocks);
  unsigned expectedCounts[1024]={};
  for(int bin=0;bin<1024;++bin)for(int group=0;group<blocks;++group) {
    unsigned count=expectedPrefix[group*1024+bin];expectedPrefix[group*1024+bin]=expectedCounts[bin];expectedCounts[bin]+=count;
  }
  require(prefix==expectedPrefix&&std::equal(counts.begin(),counts.end(),expectedCounts),"all source exclusive prefix arrays");
  int sizes[1024],nulls[1024];unsigned original[1025],aligned[1024];
  alignBuckets(counts.data(),sizes,nulls,original,aligned);
  unsigned cumulative=0,raw=0;int starts[1025]={},largest=0;
  for(int bin=0;bin<1024;++bin) {
    require(original[bin]==raw&&aligned[bin]==cumulative,"independent raw/aligned starts");
    unsigned pad=(4-counts[bin]%4)%4;
    require(unsigned(nulls[bin])==pad&&unsigned(sizes[bin])==(counts[bin]+3)/4,"alignment math");
    raw+=counts[bin];cumulative+=sizes[bin]*4;starts[bin+1]=starts[bin]+sizes[bin];largest=std::max(largest,sizes[bin]*4);
  }
  require(raw==unsigned(n)&&original[1024]==raw,"full bucket conservation");
  const int padded=cumulative,vectors=padded/4;
  std::vector<float> a(padded,-INFINITY),b(padded),sourceA(padded,-INFINITY),sourceB(padded);
  bucketScatter(values.data(),indices.data(),a.data(),prefix.data(),aligned,n);
  for(int i=0;i<n;++i) {
    int group=(i%stride)/lanes,bin=indices[i]&1023;
    unsigned target=aligned[bin]+expectedPrefix[group*1024+bin]+(unsigned(indices[i])>>10);
    require(target<unsigned(padded),"rank destination bounds");sourceA[target]=values[i];
  }
  require(std::memcmp(a.data(),sourceA.data(),size_t(padded)*4)==0,"full bucket scatter array");
  for(int i=0;i<vectors;++i) {
    storeVector(reinterpret_cast<float4*>(b.data()),i,sortElem(loadVector(reinterpret_cast<float4*>(a.data()),i)));
    storeVector(reinterpret_cast<float4*>(sourceB.data()),i,sourceSortElem(loadVector(reinterpret_cast<float4*>(sourceA.data()),i)));
  }
  require(std::memcmp(b.data(),sourceB.data(),size_t(padded)*4)==0,"full source initial float4 network array");
  printf("PASS full50m rank/count/prefix/alignment/scatter/initial networks; padded=%d largest=%d\n",padded,largest);fflush(stdout);
  int run=2,passes=0;
  while(true) {
    int perDivision=int(std::ceil(largest/(float)(run*4))),needed=perDivision*1024;
#ifdef MERGE_WG_SIZE_1
    int local=MERGE_WG_SIZE_1;
#else
    int local=208;
#endif
    int grid=needed/local+(needed%local!=0);if(grid<8){grid=8;local=needed/8+(needed%8!=0);}
    a.swap(b);sourceA.swap(sourceB);
    mergeSortPass(reinterpret_cast<float4*>(a.data()),reinterpret_cast<float4*>(b.data()),starts,
      perDivision,run,vectors,1024,grid*local,local);
    sourceMergePhase(reinterpret_cast<float4*>(sourceA.data()),reinterpret_cast<float4*>(sourceB.data()),starts,
      perDivision,run,vectors,grid*local);
    require(std::memcmp(b.data(),sourceB.data(),size_t(padded)*4)==0,"all source vectors at merge pass");
    ++passes;printf("PASS full50m source merge pass=%d run=%d\n",passes,run);fflush(stdout);
    run*=2;if(perDivision==1)break;
  }
  mergePack(reinterpret_cast<float4*>(a.data()),reinterpret_cast<float4*>(b.data()),starts,nulls,original,1024,largest);
  for(int bin=0;bin<1024;++bin)for(unsigned i=0;i<counts[bin];++i)
    require(bits(a[original[bin]+i])==bits(sourceB[starts[bin]*4+nulls[bin]+i]),"source compacted payload");
  require(std::memcmp(a.data(),standard.data(),size_t(n)*4)==0,"native standard vs source phase output");
  checkSortedMultiset(values.data(),standard.data(),n);
  printf("PASS independent FULL50000000 FP32 bit-multiset/order and every source-phase array, passes=%d\n",passes);
}
int main(int argc,char** argv) try {
  if(argc==1)fixtures();
  else {require(argc==4&&!std::strcmp(argv[1],"full"),"accuracy CLI");full(argv[2],argv[3]);}
  return 0;
}catch(const std::exception& error){std::fprintf(stderr,"FAIL: %s\n",error.what());return 1;}
