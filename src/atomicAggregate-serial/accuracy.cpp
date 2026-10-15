#include "aggregate.h"
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <climits>
#include <initializer_list>
static std::uint64_t checks=0;
static void require(bool b,const char* m){++checks;if(!b)throw std::runtime_error(m);}
static void fixtures() {
  for(int slots=1;slots<=32;++slots)for(Word initial:{Word(0),Word(0x7ffffff0),Word(0xfffffff0)}) {
    Word actual[34],cpu[32];for(int i=0;i<34;++i)actual[i]=0xcafebabe;
    for(int i=0;i<slots;++i)actual[i+1]=cpu[i]=initial+Word(i);
    for(int kernel=0;kernel<3;++kernel)for(int block=0;block<2;++block)for(int warp=0;warp<8;++warp) {
      Word tickets[32]={},reference[32]={};
      // Independent unaggregated source-equivalent RMW schedule, per lane.
      for(int lane=0;lane<32;++lane){int slot=(warp*32+lane)%slots;reference[lane]=cpu[slot];++cpu[slot];}
      aggregate_warp(actual+1,slots,warp,tickets);
      for(int lane=0;lane<32;++lane)require(tickets[lane]==reference[lane],"every return ticket matches ungrouped lane RMW");
      for(int i=0;i<slots;++i)require(actual[i+1]==cpu[i],"all cumulative actual state words");
      require(actual[0]==0xcafebabe && actual[slots+1]==0xcafebabe,"both memory guards");
      // Independent address-equality masks/exclusive ranks, not production masks.
      for(int lane=0;lane<32;++lane) {
        unsigned count=0,rank=0,first=32;
        for(int other=0;other<32;++other)if((warp*32+other)%slots==(warp*32+lane)%slots) {
          ++count;if(other<lane)++rank;if(first==32)first=other;
        }
        require(count>0&&first<=unsigned(lane)&&rank<count,"mathematical group membership/leader/rank");
        require(tickets[lane]==tickets[first]+Word(rank),"leader broadcast plus exact member rank modulo32");
      }
    }
  }
  Word state[32]={},tickets[32]={};const auto before=warp_visits;
  aggregate_kernel(state,7,3,tickets);
  require(warp_visits-before==24,"all real block-warp visits");
  for(int slot=0;slot<7;++slot)require(state[slot]==Word(3*(256/7+(slot<256%7))),"non-power-of-two source geometry");
  for(int slots:{32,16,8,4,2,1})for(int r:{1,1000,INT_MAX})
    require(legacy_expected(slots,65536,r)==Word(std::uint64_t(256/slots)*65536*r),"original host expression under explicit wrapv projection");
  std::printf("PASS fixtures checks=%llu\n",(unsigned long long)checks);
}
int main(int argc,char** argv) {
  try {
    if(argc==1){fixtures();return 0;}require(argc==2,"usage accuracy [actual capture]");
    FILE* f=std::fopen(argv[1],"rb");require(f,"open actual capture");
    std::uint64_t h[4];require(std::fread(h,sizeof(h),1,f)==1,"header");
    require(h[0]==UINT64_C(0x4147473030303031)&&h[1]>=1&&h[1]<=INT_MAX&&h[2]==65536&&h[3]==6,"source shape/repeat header");
    std::uint64_t words=0;
    for(int slots=32;slots>=1;slots/=2) {
      std::uint32_t s;Word initial[32];require(std::fread(&s,4,1,f)==1&&s==unsigned(slots),"source slot sequence");
      require(std::fread(initial,4,slots,f)==unsigned(slots),"initial actual state");
      for(int i=0;i<slots;++i)require(initial[i]==0,"actual memset-zero initial word");
      for(std::uint64_t k=0;k<h[1];++k) {
        std::uint32_t call;Word actual[32],tickets[32];
        require(std::fread(&call,4,1,f)==1&&call==k,"physical kernel snapshot sequence");
        require(std::fread(actual,4,slots,f)==unsigned(slots)&&std::fread(tickets,4,32,f)==32,"all actual state/ticket words");
        std::uint64_t wide=h[2]*256*(k+1)/slots;
        require(legacy_expected(slots,int(h[2]),int(k+1))==Word(wide),"original wrapped source CPU expectation");
        for(int i=0;i<slots;++i)require(actual[i]==Word(wide),"independent exact wide count modulo32");
        // Last ascending block, warp7, each group reserves32/slots tickets.
        std::uint64_t prior=wide-32/slots;
        for(int lane=0;lane<32;++lane) {
          unsigned rank=0;
          for(int other=0;other<lane;++other)if(other%slots==lane%slots)++rank;
          require(tickets[lane]==Word(prior+rank),"independent last-warp leader-ticket/rank formula");
        }
        words+=slots+32;
      }
      std::uint64_t total=h[2]*256*h[1]/slots;
      std::printf("independent slots=%d wide_each=%llu word_each=%u signed_decode=%lld wraps_each=%llu\n",slots,(unsigned long long)total,Word(total),(long long)(Word(total)<=INT_MAX?std::int64_t(Word(total)):std::int64_t(Word(total))-INT64_C(4294967296)),(unsigned long long)(total>>32));
    }
    require(std::fgetc(f)==EOF&&!std::ferror(f),"no trailing/truncated evidence");require(std::fclose(f)==0,"close");
    std::printf("PASS all actual states/tickets kernels=%llu words=%llu checks=%llu wide_ring_and_group_math\n",(unsigned long long)(6*h[1]),(unsigned long long)words,(unsigned long long)checks);
    return 0;
  }catch(const std::exception& e){std::fprintf(stderr,"FAIL %s checks=%llu\n",e.what(),(unsigned long long)checks);return 2;}
}
