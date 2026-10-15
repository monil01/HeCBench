#include "block.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <climits>
int sourceInitialize(int*,int*,int);
static uint64_t checks=0;
static void ck(bool ok,const char*why){++checks;if(!ok){std::fprintf(stderr,"FAIL %s at check=%llu\n",why,(unsigned long long)checks);std::exit(1);}}
// Independent exact closed form is TEST ONLY; production never uses it.
static int64_t periodic_prefix(unsigned n){unsigned q=n/17,r=n%17;return int64_t(q)*136+int64_t(r)*(int64_t(r)-1)/2;}
static void fixtures(){
 int original[TILE],original_ref[TILE],owned[TILE],owned_ref[TILE];
 ck(sourceInitialize(original,original_ref,TILE)==periodic_prefix(TILE),"literal source aggregate");
 ck(Initialize(owned,owned_ref,TILE)==periodic_prefix(TILE),"owned Initialize aggregate");
 for(unsigned i=0;i<TILE;++i){
  ck(original[i]==int(i%17)&&owned[i]==original[i],"source input formula");
  ck(original_ref[i]==periodic_prefix(i)&&owned_ref[i]==original_ref[i],"source prefix closed form");
 }
 const int impulse[]={0,31,32,63,64,255,256,511,512,1023};
 for(unsigned alg=0;alg<3;++alg)for(unsigned shape=0;shape<6;++shape)for(unsigned pattern=0;pattern<16;++pattern){
  unsigned threads=1024>>shape,items=1U<<shape;
  int input_guard[TILE+2],output_guard[TILE+3];input_guard[0]=input_guard[TILE+1]=0x12345678;
  output_guard[0]=output_guard[TILE+2]=0x23456789;
  int*in=input_guard+1,*out=output_guard+1;
  for(unsigned i=0;i<TILE;++i){
   in[i]=pattern==0?int(i%17):pattern==1?int((i*37+i/17)%257)-128:pattern==2?0:pattern==3?1:pattern==4?-1:pattern==5?int(1023-i):(int(i)==impulse[pattern-6]?7:0);
   out[i]=INT_MIN;
  }
  out[TILE]=INT_MIN;Trace trace;Work work;
  ck(block_step(in,out,threads,items,Algorithm(alg),&work,&trace),"all18 API shape step");
  ck(work.blocks==1&&work.kernels==0,"real direct-block counter");
  unsigned seen[TILE]={};int64_t wide=0;
  for(unsigned i=0;i<TILE;++i){
   // Invert global warp-striped position, independently of production traversal.
   unsigned warp=i/(WARP*items),r=i%(WARP*items),lane=r%WARP,item=r/WARP;
   unsigned owner=(warp*WARP+lane)*items+item;++seen[owner];
   ck(trace.striped[owner]==in[i],"warp-striped register load");
   ck(trace.blocked[i]==in[i],"blocked transpose identity");
   ck(wide>=INT_MIN&&wide<=INT_MAX,"independent wide representability");
   ck(trace.scanned[i]==wide&&out[i]==wide&&trace.stored[i]==wide,"every scan/store prefix vs wide");
   wide+=in[i];
   ck(int64_t(out[i])+in[i]==wide,"independent finite difference");
  }
  for(unsigned n:seen)ck(n==1,"warp/block mapping bijection");
  ck(out[TILE]==wide&&trace.stored[TILE]==wide,"aggregate vs wide sum");
  ck(input_guard[0]==0x12345678&&input_guard[TILE+1]==0x12345678&&output_guard[0]==0x23456789&&output_guard[TILE+2]==0x23456789,"guarded phase boundaries");
  ck(BlockPrefixSumKernel(in,out,3,threads,items,Algorithm(alg),&work),"three complete logical blocks");
  ck(work.blocks==4&&work.kernels==1,"real repeated-grid work counters");
  ck(out[TILE]==wide,"repeated-grid aggregate not cumulative");
 }
 int in[TILE]={},out[TILE+1];for(int&x:out)x=42;Work work;
 ck(!block_step(in,out,0,1,BLOCK_SCAN_RAKING,&work,nullptr),"invalid zero shape");
 ck(!block_step(in,out,16,64,BLOCK_SCAN_RAKING,&work,nullptr),"invalid warp shape");
 ck(!block_step(in,out,32,1,BLOCK_SCAN_RAKING,&work,nullptr),"invalid tile shape");
 ck(!block_step(in,out,1024,2,BLOCK_SCAN_RAKING,&work,nullptr),"invalid oversized tile");
 ck(!block_step(in,out,32,32,Algorithm(3),&work,nullptr),"invalid algorithm guard");
 ck(!block_step(nullptr,out,32,32,BLOCK_SCAN_RAKING,&work,nullptr),"null input guard");
 ck(!BlockPrefixSumKernel(in,out,0,32,32,BLOCK_SCAN_RAKING,&work),"zero grid guard");
 ck(work.blocks==0&&work.kernels==0,"invalid guards did no work");
 for(int x:out)ck(x==42,"invalid guards did not publish");
}
int main(int argc,char**argv){
 fixtures();
 if(argc==2){
  FILE*f=std::fopen(argv[1],"rb");ck(f!=nullptr,"capture open");uint64_t h[8];ck(std::fread(h,sizeof h,1,f)==1,"header read");
  ck(h[0]==0x424c4b5343414e31ULL&&h[1]==1&&h[2]>0&&h[2]<=INT_MAX&&h[3]>0&&h[3]<=INT_MAX&&h[4]==100&&h[5]==18&&h[6]==TILE&&h[7]==7172,"source metadata contract");
  ck(h[2]<=UINT64_MAX/(18ULL*(100+h[3])),"counter representability");
  ck(std::fseek(f,0,SEEK_END)==0&&std::ftell(f)==long(64+18*(sizeof(CaseMeta)+7172*sizeof(int)))&&std::fseek(f,64,SEEK_SET)==0,"exact capture extent");
  uint64_t total_blocks=0,total_kernels=0;
  for(unsigned k=0;k<18;++k){
   CaseMeta m;int input[TILE],reference[TILE],device_input[TILE];Snapshots s;
   ck(std::fread(&m,sizeof m,1,f)==1,"actual case metadata");
   ck(std::fread(input,sizeof input,1,f)==1&&std::fread(reference,sizeof reference,1,f)==1&&std::fread(device_input,sizeof device_input,1,f)==1&&std::fread(&s,sizeof s,1,f)==1,"complete actual case fields");
   ck(m.id==k&&m.algorithm==k/6&&m.threads==(1024U>>(k%6))&&m.items==(1U<<(k%6)),"all18 ordered original instantiations");
   ck(m.aggregate==uint64_t(periodic_prefix(TILE))&&m.grid==h[2]&&m.repeat==h[3]&&m.warmups==100&&m.unused_host_allocated==1,"actual source host contract");
   ck(m.warm_first_blocks==h[2]&&m.warm_final_blocks==100*h[2]&&m.timed_final_blocks==(100+h[3])*h[2],"actual block counter receipts");
   ck(m.warm_first_kernels==1&&m.warm_final_kernels==100&&m.timed_final_kernels==100+h[3],"actual kernel counter receipts");
   int source[TILE],source_ref[TILE];ck(sourceInitialize(source,source_ref,TILE)==int(m.aggregate),"source CPU Initialize aggregate");
   int64_t wide=0;
   for(unsigned i=0;i<TILE;++i){
    ck(input[i]==source[i]&&device_input[i]==source[i]&&input[i]==int(i%17),"every actual input/copied word");
    ck(reference[i]==source_ref[i]&&reference[i]==periodic_prefix(i),"every source host reference word");
    ck(s.warm_first[i]==wide&&s.first_copied[i]==wide&&s.warm_final[i]==wide&&s.timed_final[i]==wide,"every actual first/final warm/timed prefix");
    wide+=input[i];
    ck(wide==periodic_prefix(i+1),"independent formula vs wide enumeration");
   }
   ck(s.warm_first[TILE]==wide&&s.first_copied[TILE]==wide&&s.warm_final[TILE]==wide&&s.timed_final[TILE]==wide,"all actual phase aggregates");
   for(unsigned i=0;i<TILE;++i)ck(s.timed_final[i+1]-s.timed_final[i]==input[i],"all actual timed finite differences");
   total_blocks+=m.timed_final_blocks;total_kernels+=m.timed_final_kernels;
  }
  ck(std::fgetc(f)==EOF&&std::fclose(f)==0,"no trailing/close");
  ck(total_blocks==18*h[2]*(100+h[3])&&total_kernels==18*(100+h[3]),"complete actual work totals");
  std::printf("actual cases18; blocks=%llu; kernels=%llu; item-visits=%llu; aggregate=%lld; phase captures only (NOT per-block history)\n",(unsigned long long)total_blocks,(unsigned long long)total_kernels,(unsigned long long)(total_blocks*TILE),(long long)periodic_prefix(TILE));
 }
 else ck(argc==1,"one optional complete capture");
 std::printf("PASS source CPU/public API stages + independent exact math; checks=%llu\n",(unsigned long long)checks);
}
