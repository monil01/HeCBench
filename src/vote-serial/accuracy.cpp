// Original native helpers plus independent uint32 mask/popcount/DeMorgan math.
#define main benchmark_main
#include "main.cpp"
#undef main
#include <stdexcept>
#include <algorithm>

static uint64_t checks=0;
static void require(bool ok,const char *what) {++checks;if(!ok)throw std::runtime_error(what);}
static unsigned population(uint32_t mask) {
  unsigned count=0;
  for(int bit=0;bit<32;++bit) {count+=mask&uint32_t(1);mask>>=1;}
  return count;
}
static uint32_t truth_mask(const unsigned int *input) {
  uint32_t mask=0;
  for(int lane=0;lane<32;++lane)if(input[lane]!=0U)mask|=uint32_t(1)<<lane;
  return mask;
}
static void check_mask(uint32_t mask) {
  unsigned ones=population(mask),zeros=population(uint32_t(~mask));
  require(ones+zeros==32,"full32 mask population partition");
  require((ones!=0)==!(zeros==32),"ANY DeMorgan NOT ALL NOT");
  require((ones==32)==!(zeros!=0),"ALL DeMorgan NOT ANY NOT");
}
static void check_votes(const unsigned int *input,const unsigned int *any,const unsigned int *all) {
  for(int warp=0;warp<4;++warp) {
    uint32_t mask=truth_mask(input+warp*32);check_mask(mask);
    unsigned count=population(mask),source_any=0,source_all=1;
    for(int peer=0;peer<32;++peer) {
      source_any|=input[warp*32+peer]!=0U;source_all&=input[warp*32+peer]!=0U;
    }
    for(int lane=0;lane<32;++lane) {
      int i=warp*32+lane;
      require(any[i]==source_any&&all[i]==source_all,"scalar sourceCPU logical collective/broadcast");
      require(any[i]==unsigned(count>0)&&all[i]==unsigned(count==32),"independent mask/popcount everylane");
    }
  }
}
static void fixtures() {
  unsigned int input[130],before[130],a[130],b[130];
  const unsigned sentinel=0xabcdef01U;
  for(unsigned pattern=0;pattern<65536;++pattern) {
    uint32_t mask=uint32_t(pattern)|(uint32_t(pattern^0xa55aU)<<16);
    const uint32_t masks[]={mask,uint32_t(~mask),uint32_t((mask<<13)|(mask>>19)),
                            uint32_t(pattern)|(uint32_t(pattern)<<16)};
    input[0]=input[129]=a[0]=a[129]=b[0]=b[129]=sentinel;
    for(int warp=0;warp<4;++warp)for(int lane=0;lane<32;++lane)
      input[1+warp*32+lane]=(masks[warp]&(uint32_t(1)<<lane))?(uint32_t(1)<<((lane*7)%32)):0U;
    std::memcpy(before,input,sizeof(input));
    vote_any_step(input+1,a+1);vote_all_step(input+1,b+1);check_votes(input+1,a+1,b+1);
    require(!std::memcmp(before,input,sizeof(input)),"all predicate inputs immutable");
    require(a[0]==sentinel&&a[129]==sentinel&&b[0]==sentinel&&b[129]==sentinel,"128-lane output guards");
  }
  for(int mode=0;mode<2;++mode)for(int bit=0;bit<32;++bit) {
    for(int i=0;i<128;++i)input[1+i]=mode?0xffffffffU:0U;
    for(int warp=0;warp<4;++warp)input[1+warp*32+bit]=mode?0U:(uint32_t(1)<<bit);
    vote_any_step(input+1,a+1);vote_all_step(input+1,b+1);check_votes(input+1,a+1,b+1);
    require(a[1]==1&&b[1]==0,"each singletrue/singlefalse lane incl31");
  }
  for(unsigned value:{0U,0xffffffffU}) {
    for(int i=0;i<128;++i)input[1+i]=value;
    vote_any_step(input+1,a+1);vote_all_step(input+1,b+1);check_votes(input+1,a+1,b+1);
    require(a[1]==unsigned(value!=0)&&b[1]==unsigned(value!=0),"empty/fullmask collective identity");
  }
  genVoteTestPattern(input+1,128);vote_any_step(input+1,a+1);vote_all_step(input+1,b+1);
  check_votes(input+1,a+1,b+1);
  require(checkResultsVoteAnyKernel1(a+1,128,32)==0,"original ANY helper");
  require(checkResultsVoteAllKernel2(b+1,128,32)==0,"original ALL helper");

  bool info[290];std::fill(info,info+290,true);
  // Known TRUE poisons in false ALL branches must NOT be overwritten/cleared.
  for(int iteration=0;iteration<3;++iteration) {
    vote_mixed_step(info+1);
    for(int tx=0;tx<96;++tx) {
      require(info[1+tx*3]==(tx>=32),"mixed ANY 0/16/32 true-lane populations");
      require(info[1+tx*3+1]==(tx>=48),"mixed direct lower/upperhalf predicate");
      require(info[1+tx*3+2],"mixed false ALL conditional preserves true poison");
    }
    require(info[0]&&info[289],"96-lane bool output guards");
  }
  unsigned char warm[224];pack_defined_warm(info+1,warm);
  int cursor=0;
  for(int flat=0;flat<288;++flat) {
    if(flat%3==2&&flat<192)continue;
    int tx=flat/3,component=flat%3;
    bool expected=component==0?tx>=32:(component==1?tx>=48:true);
    require(warm[cursor++]==unsigned(expected),"defined-only warm packing excludes all64poison slots");
  }
  require(cursor==224,"warm defined count");
  std::memset(info+1,0,288);vote_mixed_step(info+1);
  for(int tx=0;tx<64;++tx)require(!info[1+tx*3+2],"timed false ALL slots remain reset zero");
  require(checkResultsVoteAnyKernel3(info+1,96)==0,"original mixed helper after real reset");
  require(info[0]&&info[289],"bool guards after reset/timed");
  printf("fixtures PASS checks=%llu exhaustive_16bit_patterns=65536 single_lane_cases=64 full32mask=YES "
         "DeMorgan=YES conditional_no_store=YES warm_unwritten_slots_NOT_READ=64\n",(unsigned long long)checks);
}
static void read_exact(FILE *f,void *p,size_t bytes) {require(std::fread(p,1,bytes,f)==bytes,"capture truncated");}
static void validate(const char *path) {
  FILE *file=std::fopen(path,"rb");require(file,"capture open");uint64_t outer[6];read_exact(file,outer,sizeof(outer));
  require(outer[0]==0x564f544543415031ULL&&outer[1]==1&&outer[2]>0&&outer[2]<=INT_MAX&&
          outer[3]==4&&outer[4]==32&&outer[5]==6,"repeat/fullmask/geometries header");
  uint64_t repeat=outer[2];unsigned int input[128];read_exact(file,input,sizeof(input));
  for(int i=0;i<128;++i) {
    unsigned expected=i<32?0U:(i<64?((i&1)?unsigned(i):0U):(i<96?((i&1)?0U:unsigned(i)):0xffffffffU));
    require(input[i]==expected,"all actual original input pattern payloads");
  }
  uint64_t total_fields=0,total_steps=0,total_collectives=0,total_lane_votes=0;
  for(int family=0;family<3;++family)for(int phase=0;phase<2;++phase) {
    if(family==2&&phase==1) {
      uint64_t event[2];read_exact(file,event,sizeof(event));
      require(event[0]==0x5245534554565431ULL&&event[1]==288,"actual reset event ordering");
      unsigned char reset[288];read_exact(file,reset,sizeof(reset));
      for(unsigned char value:reset)require(value==0,"entire actual timed memset288 zero");
    }
    uint64_t h[6];read_exact(file,h,sizeof(h));
    uint64_t fields=family==2?(phase?288:224):128,unit=family==2?1:4;
    require(h[0]==uint64_t(family)&&h[1]==uint64_t(phase)&&h[2]==repeat&&h[3]==fields&&
            h[4]==unit&&h[5]==uint64_t(family==2&&!phase?64:0),"phase/defined-mask header");
    unsigned char payload[512];read_exact(file,payload,size_t(fields*unit));
    if(family<2) {
      unsigned int actual[128];std::memcpy(actual,payload,sizeof(actual));
      for(int warp=0;warp<4;++warp) {
        unsigned source=family==0?0:1;
        for(int peer=0;peer<32;++peer) {
          unsigned predicate=input[warp*32+peer]!=0U;
          if(family==0)source|=predicate;else source&=predicate;
        }
        uint32_t mask=truth_mask(input+warp*32);check_mask(mask);unsigned ones=population(mask);
        unsigned independent=family==0?(ones>0):(ones==32);
        for(int lane=0;lane<32;++lane) {
          require(actual[warp*32+lane]==source,"all actual fields scalar sourceCPU");
          require(actual[warp*32+lane]==independent,"all actual fields mask/popcount math");
        }
      }
      if(phase)require((family==0?checkResultsVoteAnyKernel1(actual,128,32):
                                  checkResultsVoteAllKernel2(actual,128,32))==0,"original source helper output");
    } else {
      int cursor=0;bool timed[288]={};
      for(int flat=0;flat<288;++flat) {
        if(!phase&&flat%3==2&&flat<192)continue; // deliberately no source undefined-slot claim
        int tx=flat/3,warp=tx/32,component=flat%3;
        unsigned source_any=0,source_all=1;uint32_t mask=0;
        for(int lane=0;lane<32;++lane) {
          unsigned predicate=unsigned(warp*32+lane>=48);
          source_any|=predicate;source_all&=predicate;
          if(predicate)mask|=uint32_t(1)<<lane;
        }
        unsigned source=component==0?source_any:(component==1?unsigned(tx>=48):source_all);
        unsigned independent=component==0?unsigned(population(mask)>0):
                             (component==1?unsigned((mask&(uint32_t(1)<<(tx%32)))!=0):unsigned(population(mask)==32));
        check_mask(mask);
        require(payload[cursor]<=1&&payload[cursor]==source,"actual mixed fields sourceCPU/reset semantics");
        require(payload[cursor]==independent,"actual mixed independent bitset math");
        if(phase)timed[flat]=payload[cursor]!=0;
        ++cursor;
      }
      require(uint64_t(cursor)==fields,"defined mixed field count");
      if(phase)require(checkResultsVoteAnyKernel3(timed,96)==0,"original mixed native helper");
    }
    for(uint64_t start=0;start<repeat;start+=1000000) {
      uint64_t end=std::min(start+1000000,repeat),row[5];read_exact(file,row,sizeof(row));
      require(row[0]==start&&row[1]==end&&row[2]==end&&row[3]==end*fields&&row[4]==0,
              "complete per-iteration whole-state comparison aggregate, not sampling");
    }
    uint64_t footer[4];read_exact(file,footer,sizeof(footer));
    require(footer[0]==repeat&&footer[1]==repeat*fields&&footer[2]==0&&footer[3]==0x454e44564f544531ULL,
            "actual completed iterations/full fields phase footer");
    total_fields+=repeat*fields;total_steps+=repeat;
    total_collectives+=repeat*(family==2?6:4);total_lane_votes+=repeat*(family==2?192:128);
  }
  int errors[3];read_exact(file,errors,sizeof(errors));
  require(errors[0]==0&&errors[1]==0&&errors[2]==0,"actual original three native error counts");
  uint64_t end[4];read_exact(file,end,sizeof(end));
  require(end[0]==total_steps&&end[1]==total_collectives&&end[2]==total_lane_votes&&end[3]==0x454e44564f544531ULL,
          "actual CPU iteration/collective/lane-participation totals");
  require(std::fgetc(file)==EOF,"capture exact EOF");std::fclose(file);
  printf("full_accuracy PASS file=%s repeat=%llu CPU_iteration_steps=%llu logical_warp_collectives=%llu "
         "lane_vote_participations=%llu actual_defined_fields=%llu unique_defined_fields=1024 checks=%llu "
         "source_mismatch=0 independent_mask_mismatch=0 warm_unobserved_slots=64 no_GPU_instruction_count_claim\n",
         path,(unsigned long long)repeat,(unsigned long long)total_steps,(unsigned long long)total_collectives,
         (unsigned long long)total_lane_votes,(unsigned long long)total_fields,(unsigned long long)checks);
}
int main(int argc,char **argv) {
  try {
    if(argc==2&&!std::strcmp(argv[1],"--fixtures"))fixtures();
    else if(argc==3&&!std::strcmp(argv[1],"--validate"))validate(argv[2]);
    else {std::fprintf(stderr,"Usage: %s --fixtures | --validate ACTUAL_CAPTURE\n",argv[0]);return 1;}
    return 0;
  } catch(const std::exception &e) {std::fprintf(stderr,"accuracy FAIL %s checks=%llu\n",e.what(),
          (unsigned long long)checks);return 3;}
}
