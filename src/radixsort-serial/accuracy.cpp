// Source-phase CPU model and independent stable comparison oracle.
// Source arithmetic is derived from NVIDIA OMP/CUDA kernels (original license
// retained in production files); comparison oracle is NOT production code.
#define main radixsort_program_main
#include "main.cpp"
#undef main
#include <vector>
#include <stdexcept>
#include <algorithm>

static void require(bool ok,const char* what) {
  if(!ok)throw std::runtime_error(what);
}
static void same(const std::vector<unsigned>& a,const std::vector<unsigned>& b,const char* phase) {
  require(a==b,phase);
}
struct Buffers {
  std::vector<unsigned> keys,temp,counters,offsets,sums,buffer;
  explicit Buffers(unsigned n):keys(n),temp(n),counters(n/16),offsets(n/16),sums(n/16),buffer(n/16384){}
  void sort(unsigned bits) {radixSortKeys(keys.data(),temp.data(),counters.data(),offsets.data(),sums.data(),buffer.data(),keys.size(),bits,1);}
};
// CUDA scanwarp lockstep semantics: each stage reads the previous complete stage.
static void sourceWarp(std::vector<unsigned>& lane,unsigned group) {
  for(unsigned distance=1;distance<group;distance*=2) {
    const std::vector<unsigned> previous=lane;
    for(unsigned i=0;i<lane.size();++i)
      if(i%group>=distance)lane[i]=previous[i]+previous[i-distance];
  }
}
static void sourceLocal(const std::vector<unsigned>& input,std::vector<unsigned>& output,unsigned start) {
  for(unsigned block=0;block<input.size()/512;++block) {
    unsigned keys[512],shared[512],pred[512],sum[512];
    for(unsigned i=0;i<512;++i)keys[i]=input[block*512+i];
    for(unsigned bit=start;bit<start+4;++bit) {
      std::vector<unsigned> totals(128),warp(4);
      for(unsigned lane=0;lane<128;++lane) {
        unsigned prefix=0;
        for(unsigned component=0;component<4;++component) {
          unsigned i=lane*4+component;pred[i]=!((keys[i]>>bit)&1);sum[i]=prefix;prefix+=pred[i];
        }
        totals[lane]=prefix;
      }
      const std::vector<unsigned> originalTotals=totals;
      sourceWarp(totals,32);
      for(unsigned i=0;i<4;++i)warp[i]=totals[i*32+31];
      const std::vector<unsigned> originalWarp=warp;
      sourceWarp(warp,4);
      const unsigned trueCount=warp[3];
      for(unsigned lane=0;lane<128;++lane) {
        const unsigned prefix=totals[lane]-originalTotals[lane]+warp[lane/32]-originalWarp[lane/32];
        for(unsigned component=0;component<4;++component) {
          unsigned i=lane*4+component,address=prefix+sum[i];
          unsigned rank=pred[i]?address:trueCount+i-address;
          shared[(rank&3)*128+(rank>>2)]=keys[i];
        }
      }
      for(unsigned lane=0;lane<128;++lane)for(unsigned c=0;c<4;++c)
        keys[lane*4+c]=shared[lane+c*128];
    }
    for(unsigned i=0;i<512;++i)output[block*512+i]=keys[i];
  }
}
static void sourceCounters(const std::vector<unsigned>& temp,std::vector<unsigned>& counts,
    std::vector<unsigned>& offsets,unsigned start) {
  const unsigned blocks=temp.size()/256;
  for(unsigned block=0;block<blocks;++block) {
    unsigned radix[256],starts[16]={};
    for(unsigned i=0;i<256;++i)radix[i]=(temp[block*256+i]>>start)&15;
    for(unsigned i=1;i<256;++i)if(radix[i]!=radix[i-1])starts[radix[i]]=i;
    for(unsigned bin=0;bin<16;++bin)offsets[block*16+bin]=starts[bin];
    for(unsigned i=1;i<256;++i)if(radix[i]!=radix[i-1])
      starts[radix[i-1]]=i-starts[radix[i-1]];
    starts[radix[255]]=256-starts[radix[255]];
    for(unsigned bin=0;bin<16;++bin)counts[bin*blocks+block]=starts[bin];
  }
}
static void sourceScanLocal1(const std::vector<unsigned>& input,std::vector<unsigned>& output) {
  for(unsigned block=0;block<input.size()/1024;++block) {
    unsigned privatePrefix[1024];std::vector<unsigned> totals(256);
    for(unsigned lane=0;lane<256;++lane) {
      unsigned sum=0;
      for(unsigned c=0;c<4;++c) {unsigned i=lane*4+c;sum+=input[block*1024+i];privatePrefix[i]=sum;}
      totals[lane]=sum;
    }
    // CUDA default scan1Inclusive naive shared-memory snapshot phases.
    const std::vector<unsigned> original=totals;
    sourceWarp(totals,256);
    for(unsigned lane=0;lane<256;++lane)for(unsigned c=0;c<4;++c) {
      unsigned i=lane*4+c;
      output[block*1024+i]=privatePrefix[i]+totals[lane]-original[lane]-input[block*1024+i];
    }
  }
}
static void sourceScanLocal2(const std::vector<unsigned>& src,const std::vector<unsigned>& local,
    std::vector<unsigned>& buffer) {
  for(unsigned group=0;group<(buffer.size()+255)/256;++group) {
    std::vector<unsigned> totals(256);
    for(unsigned lane=0;lane<256;++lane) {
      unsigned i=group*256+lane;if(i<buffer.size())totals[lane]=local[i*1024+1023]+src[i*1024+1023];
    }
    auto initial=totals;sourceWarp(totals,buffer.size());
    for(unsigned lane=0;lane<256;++lane) {
      unsigned i=group*256+lane;if(i<buffer.size())buffer[i]=totals[lane]-initial[lane];
    }
  }
}
static void sourceUniform(std::vector<unsigned>& output,const std::vector<unsigned>& buffer) {
  for(unsigned group=0;group<buffer.size();++group)for(unsigned lane=0;lane<256;++lane)
    for(unsigned c=0;c<4;++c)output[group*1024+lane*4+c]+=buffer[group];
}
static void sourceReorder(const std::vector<unsigned>& temp,const std::vector<unsigned>& offsets,
    const std::vector<unsigned>& prefix,std::vector<unsigned>& output,unsigned start) {
  const unsigned blocks=temp.size()/256;
  for(unsigned block=0;block<blocks;++block)for(unsigned lane=0;lane<128;++lane)
    for(unsigned half=0;half<2;++half) {
      unsigned local=lane+128*half,key=temp[block*256+local],bin=(key>>start)&15;
      unsigned target=prefix[bin*blocks+block]+local-offsets[block*16+bin];
      require(target<output.size(),"source destination bound");output[target]=key;
    }
}
static int compareUint(const void* left,const void* right) {
  unsigned a=*static_cast<const unsigned*>(left),b=*static_cast<const unsigned*>(right);
  return (a>b)-(a<b);
}
struct Pair {unsigned key,index;};
static unsigned comparisonMask;
static int comparePair(const void* left,const void* right) {
  const Pair a=*static_cast<const Pair*>(left),b=*static_cast<const Pair*>(right);
  const unsigned ka=a.key&comparisonMask,kb=b.key&comparisonMask;
  return ka!=kb?(ka>kb)-(ka<kb):(a.index>b.index)-(a.index<b.index);
}
static void stableCases() {
  const unsigned n=32768;
  for(unsigned payloadMode=0;payloadMode<2;++payloadMode)
  for(unsigned mode=0;mode<7;++mode)for(unsigned bits:{0u,1u,4u,7u,16u,31u,32u}) {
    Buffers b(n);std::vector<unsigned> value(n),tempValue(n);std::vector<Pair> expected(n);
    unsigned state=123456789;
    for(unsigned i=0;i<n;++i) {
      state=state*1664525u+1013904223u;
      const unsigned key=mode==0?0:mode==1?~0u:mode==2?i:mode==3?n-i:
        mode==4?state%17:mode==5?(i%2?0x80000000u:0x7fffffffu):state;
      b.keys[i]=key;value[i]=payloadMode?(i^0xa5a5a5a5u):i;expected[i]={key,i};
    }
    const unsigned rounded=(bits+3)/4*4;
    comparisonMask=rounded==32?~0u:rounded?(1u<<rounded)-1:0;
    qsort(expected.data(),n,sizeof(Pair),comparePair);
    radixSortKeyValues(b.keys.data(),value.data(),b.temp.data(),tempValue.data(),b.counters.data(),
      b.offsets.data(),b.sums.data(),b.buffer.data(),n,bits,1);
    for(unsigned i=0;i<n;++i)require(b.keys[i]==expected[i].key&&value[i]==
      (payloadMode?(expected[i].index^0xa5a5a5a5u):expected[i].index),
      "independent stable key/value comparison");
  }
  printf("PASS independent stable key/value oracle: 98 cases, indices/opaque payloads/duplicates/ties/highbit/partial-nibble/zero-bit/all bins\n");
}
static void scansAndGuards() {
  unsigned log;
  require(factorRadix2(log,0)==0&&log==0,"factor zero");
  require(factorRadix2(log,12)==3&&log==2,"factor composite");
  for(unsigned length:{2048u,4096u,262144u})for(unsigned batch:{1u,2u,3u}) {
    std::vector<unsigned> input(length*batch),actual(length*batch),buffer(length*batch/1024);
    for(unsigned i=0;i<input.size();++i)input[i]=i%11==0?~0u:i*11939u;
    scanExclusiveLarge(actual.data(),input.data(),buffer.data(),batch,length,0);
    for(unsigned group=0;group<batch;++group) {
      uint64_t sum=0;
      for(unsigned i=0;i<length;++i) {require(actual[group*length+i]==unsigned(sum),"independent modulo32 batch prefix");sum+=input[group*length+i];}
    }
  }
  Buffers b(32768);
  unsigned rejected=0;
  for(unsigned bad:{0u,1024u,32769u,8388608u}) {
    try {radixSortKeys(b.keys.data(),b.temp.data(),b.counters.data(),b.offsets.data(),b.sums.data(),b.buffer.data(),bad,32,1);}
    catch(const std::invalid_argument&) {++rejected;}
  }
  try {b.sort(33);}catch(const std::invalid_argument&){++rejected;}
  try {scanExclusiveLarge(nullptr,b.keys.data(),b.buffer.data(),1,2048,0);}
  catch(const std::invalid_argument&){++rejected;}
  require(rejected==6,"shape/null guards");
  unsigned empty=0,badIndex=1;
  require(verifySortUint(&empty,nullptr,&empty,0),"empty predicate guard");
  require(!verifySortUint(&empty,&badIndex,&empty,1),"value bounds predicate guard");
  printf("PASS independent modulo32 hierarchical/batched scan and native/helper negative guards\n");
}
int main(int argc,char** argv) try {
  if(argc==1) {stableCases();scansAndGuards();return 0;}
  require(argc==2&&!strcmp(argv[1],"full"),"accuracy CLI");
  constexpr unsigned n=4194304;
  Buffers b(n);makeRandomUintVector(b.keys.data(),n,32);
  auto referenceKeys=b.keys;auto golden=b.keys;
  qsort(golden.data(),golden.size(),sizeof(unsigned),compareUint);
  std::vector<unsigned> local(n),counts(n/16),offsets(n/16),prefix(n/16),buffer(n/16384),output(n);
  for(unsigned start=0;start<32;start+=4) {
    sourceLocal(referenceKeys,local,start);
    radixSortBlocksKeysOnly(b.keys.data(),b.temp.data(),4,start,n);
    same(b.temp,local,"source local-rank/shared scatter/gather");
    sourceCounters(local,counts,offsets,start);
    findRadixOffsets(b.temp.data(),b.counters.data(),b.offsets.data(),start,n);
    same(b.counters,counts,"source counters");same(b.offsets,offsets,"source block offsets");
    sourceScanLocal1(counts,prefix);
    scanExclusiveLocal1(b.sums.data(),b.counters.data(),prefix.size()/1024,1024);
    same(b.sums,prefix,"source local1 scan");
    sourceScanLocal2(counts,prefix,buffer);
    scanExclusiveLocal2(b.buffer.data(),b.sums.data(),b.counters.data(),1,256);
    same(b.buffer,buffer,"source local2 top scan");
    sourceUniform(prefix,buffer);uniformUpdate(b.sums.data(),b.buffer.data(),256);
    same(b.sums,prefix,"source uniform update");
    sourceReorder(local,offsets,prefix,output,start);
    reorderDataKeysOnly(b.keys.data(),b.temp.data(),b.offsets.data(),b.sums.data(),b.counters.data(),start,n);
    same(b.keys,output,"source global reorder");referenceKeys=output;
    printf("PASS full source phases: startbit=%u all4194304 keys/counters/scan/reorder exact\n",start);fflush(stdout);
  }
  same(b.keys,golden,"independent full comparison sort");
  {
    Buffers pairs(n);makeRandomUintVector(pairs.keys.data(),n,32);
    std::vector<unsigned> values(n),temporary(n);std::vector<Pair> stable(n);
    for(unsigned i=0;i<n;++i) {values[i]=i;stable[i]={pairs.keys[i],i};}
    comparisonMask=~0u;qsort(stable.data(),n,sizeof(Pair),comparePair);
    radixSortKeyValues(pairs.keys.data(),values.data(),pairs.temp.data(),temporary.data(),
      pairs.counters.data(),pairs.offsets.data(),pairs.sums.data(),pairs.buffer.data(),n,32,1);
    for(unsigned i=0;i<n;++i)require(pairs.keys[i]==stable[i].key&&values[i]==stable[i].index,
      "full original-size stable key/value oracle");
    printf("PASS full original-size stable key/value oracle: all4194304 key/index pairs exact\n");
  }
  if(const char* path=getenv("RADIXSORT_RESULTS")) {
    FILE* file=fopen(path,"wb");require(file,"golden file open");
    bool written=fwrite(golden.data(),sizeof(unsigned),golden.size(),file)==golden.size();
    int closed=fclose(file);require(written&&!closed,"golden file write");
  }
  printf("PASS full original source phase/output and independent comparison oracle: 4194304 uint32 keys, exact\n");
  return 0;
} catch(const std::exception& error) {fprintf(stderr,"FAIL: %s\n",error.what());return 1;}
