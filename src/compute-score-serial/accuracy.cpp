#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <climits>
#include <vector>
#include <cstring>
#include "score_kernels.h"
#include "source_cpu.h"
static uint64_t checks=0,workers=0;
static std::vector<unsigned char> seen;
static void need(bool ok,const char *label) {
  ++checks;if(!ok){fprintf(stderr,"FAIL check%llu: %s\n",(unsigned long long)checks,label);exit(1);}
}
void score_lane_seen(uint team,uint lane,uint gid) {
  need(lane<8&&gid==team*8+lane&&gid<seen.size(),"actual 8-worker source index");
  need(seen[gid]++==0,"every worker once/no stub duplication");++workers;
}
// Independent bit contribution/product modulus, not source mulfp/mask code.
static ulong math_product(ulong weight,uint frequency) {
  uint64_t low=0,high=0;
  for(unsigned bit=0;bit<64;++bit)if((weight/(UINT64_C(1)<<bit))%2) {
    if(bit<20)low+=UINT64_C(1)<<bit;
    if(bit>=24&&bit<40)high+=UINT64_C(1)<<(bit-24);
  }
  return (low*frequency%UINT64_C(4294967296))+
      (high*frequency%UINT64_C(4294967296))*UINT64_C(16777216);
}
static bool math_bit(const std::vector<uint>&b,uint id) {
  unsigned first=id/32,second=id%524288;
  return (b[first/32]/(UINT32_C(1)<<(first%32)))%2 &&
         (b[second/32]/(UINT32_C(1)<<(second%32)))%2;
}
int main() {
  need(sizeof(uint)==4&&sizeof(ulong)==8,"source LP64 scalar ABI");
  const ulong weights[]={0,1,10,0xfffff,0xf00000,0x1000000,0xffffffffffUL,ULONG_MAX};
  for(ulong w:weights)for(uint f:{0u,1u,2u,127u,254u,255u,UINT_MAX}) {
    need(mulfp(w,f)==math_product(w,f),"bit holes/uint32 product wrap exact");
    need(mulfp(w,f)==source_cpu::mulfp(w,f),"literal CUDA mulfp exact");
  }
  std::vector<ulong> dict(16777216,0);
  std::vector<uint> bloom(16384,0);
  const uint ids[]={0,1,31,32,33,63,64,524287,524288,16777215};
  for(unsigned j=1;j<10;++j){dict[ids[j]]=weights[j%8];
    unsigned bit1=ids[j]/32,bit2=ids[j]%524288;
    bloom[bit1/32]|=UINT32_C(1)<<(bit1%32);bloom[bit2/32]|=UINT32_C(1)<<(bit2%32);}
  // id0 absent but passes bits set by profile1: explicit false positive.
  need(dict[0]==0&&math_bit(bloom,0),"known Bloom false positive, not membership");
  auto real_bloom=bloom;
  for(uint groups:{0u,1u,2u,7u,8u,9u,63u,64u,65u,257u})for(int pattern=0;pattern<3;++pattern) {
    bloom=real_bloom;if(pattern==1)for(auto &b:bloom)b=UINT_MAX;
    if(pattern==2)for(auto &b:bloom)b=0;
    std::vector<uint>a(size_t(groups)*64),b(a.size());
    for(size_t j=0;j<a.size();++j){uint id=ids[j%10],f=j%256;
      a[j]=(id<<8)|f;b[j]=(ids[(j+3)%10]<<8)|(255-f);
      if(j%11==0)a[j]=0xffffffff;if(j%13==0)b[j]=0xffffffff;}
    std::vector<uint> hi(groups+2,0xabcdef01),lo(hi),rh(hi),rl(hi);
    seen.assign(size_t(groups)*8,0);
    score_compute(a.data(),b.data(),dict.data(),bloom.data(),groups,hi.data()+1,lo.data()+1);
    source_cpu::compute(a.data(),b.data(),dict.data(),dict.data(),bloom.data(),rh.data()+1,rl.data()+1,groups);
    need(hi==rh&&lo==rl,"all partial high/low words literal source exact with guards");
    for(unsigned char v:seen)need(v==1,"all manual-vector workers covered");
    for(uint group=0;group<groups;++group) {
      ulong expected=0;
      for(uint k=0;k<64;++k)for(int dim=0;dim<2;++dim) {
        uint entry=dim?b[group*64+k]:a[group*64+k];
        if(entry!=UINT_MAX&&math_bit(bloom,entry/256))expected+=math_product(dict[entry/256],entry%256);
      }
      need(hi[group+1]==expected/UINT64_C(4294967296)&&lo[group+1]==expected%UINT64_C(4294967296),"independent group/filter/packed term/fixedpoint score");
    }
    // Inclusive ranges: last group, one group, overlapping multi-group docs;
    // arbitrary non64 document tails accepted by actual OMP second stage.
    uint docs=groups?groups+3:0;
    std::vector<ulong> info(docs),score(docs+2,ULONG_MAX),reference(score);
    for(uint d=0;d<docs;++d){uint first=d%groups,last=first+(d%3);
      if(last>=groups)last=groups-1;info[d]=(ulong(first)<<32)|last;}
    score_reduce(info.data(),hi.data()+1,lo.data()+1,docs,score.data()+1);
    source_cpu::reduction(info.data(),rh.data()+1,rl.data()+1,reference.data()+1,docs);
    need(score==reference,"source reduction all scores/guards exact");
    for(uint d=0;d<docs;++d){ulong expected=0;
      for(uint k=uint(info[d]>>32);k<=uint(info[d]);++k)expected+=(ulong(hi[k+1])<<32)|lo[k+1];
      need(score[d+1]==expected,"independent inclusive document range / high-low recovery");}
  }
  // Upper/lower carry and unsigned64 wrap across an inclusive doc interval.
  uint high[2]={UINT_MAX,0},low[2]={UINT_MAX,2};ulong info=1,result=0;
  score_reduce(&info,high,low,1,&result);need(result==1,"source ulong modulo reduction overflow");
  // Independent known-count fixture at the ACTUAL original generated full
  // group/worker extent. Not a replacement corpus or reduced standard run.
  {
    const uint groups=845601;
    std::vector<uint>a(size_t(groups)*64,257),b(a.size(),258);
    std::vector<uint> hi(groups),lo(groups),rh(groups),rl(groups);
    std::fill(dict.begin(),dict.end(),0);dict[1]=10;
    std::fill(bloom.begin(),bloom.end(),0);bloom[0]=3;
    seen.assign(size_t(groups)*8,0);
    score_compute(a.data(),b.data(),dict.data(),bloom.data(),groups,hi.data(),lo.data());
    source_cpu::compute(a.data(),b.data(),dict.data(),dict.data(),bloom.data(),rh.data(),rl.data(),groups);
    for(unsigned char v:seen)need(v==1,"every actual full-shape logical worker executes once");
    for(uint g=0;g<groups;++g) {
      need(hi[g]==0&&lo[g]==1920,"independent full-shape 64*10*(1+2) known group count");
      need(hi[g]==rh[g]&&lo[g]==rl[g],"full-shape literal source CPU partial arrays exact");
    }
  }
  printf("PASS %llu source/math/filter/precision/padding/range/guard checks; %llu actual logical workers observed\n",
    (unsigned long long)checks,(unsigned long long)workers);
}
