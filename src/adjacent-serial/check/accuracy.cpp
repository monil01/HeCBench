// Separate source arithmetic and independent block-operator tests. No new
// production templates; instantiate/call only the original five block sizes.
#include "../kernels.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
static void need(bool ok,const char *why){if(!ok){fprintf(stderr,"FAIL: %s\n",why);exit(1);}}
static void call(int threads,const int *in,int *out,bool left,int n) {
  switch(threads){case 64:BlockAdjDiffKernel<64>(in,out,left,n);break;case 128:BlockAdjDiffKernel<128>(in,out,left,n);break;case 256:BlockAdjDiffKernel<256>(in,out,left,n);break;case 512:BlockAdjDiffKernel<512>(in,out,left,n);break;case 1024:BlockAdjDiffKernel<1024>(in,out,left,n);break;default:need(false,"block size");}
}
// Original OMP host-reference expressions for disjoint left/right. For the
// composed phase, CUDA/CUB publication requires an immutable block snapshot
// of all left results before the in-place right operation.
static void source(const int *in,int *out,int count,int phase) {
  if(phase==1 || phase==2) {
    for(int k=0;k<count;++k)out[k]=phase==1?(k==0?in[k]:in[k]-in[k-1]):(k+1==count?in[k]:in[k]-in[k+1]);
  } else {
    std::vector<int>left(count);source(in,left.data(),count,1);
    for(int k=0;k<count;++k)out[k]=k+1==count?left[k]:left[k]-left[k+1];
  }
}
// Independent matrix action: L=I-shift_down, R=L^T, each block resets. R*L is
// a tridiagonal positive-definite matrix (last diagonal1, other diagonals2).
// Integer-wide test arithmetic is not a change to source int production.
static int64_t independent(const int *in,int k,int count,int phase) {
  if(phase==1)return (int64_t)in[k]-(k?in[k-1]:0);
  if(phase==2)return (int64_t)in[k]-(k+1<count?in[k+1]:0);
  return (k+1<count?2LL:1LL)*in[k]-(k?in[k-1]:0)-(k+1<count?in[k+1]:0);
}
static void case_check(int threads,const std::vector<int> &input,int n) {
  int tile=4*threads,covered=n/tile*tile;
  for(int phase=1;phase<=3;++phase) {
    std::vector<int>out(input.size(),123456),expected=out;
    for(int start=0;start<covered;start+=tile) {
      source(input.data()+start,expected.data()+start,tile,phase);
      for(int k=0;k<tile;++k)need(expected[start+k]==independent(input.data()+start,k,tile,phase),"source vs independent matrix action");
    }
    call(threads,input.data(),out.data(),phase!=2,n);
    if(phase==3)call(threads,out.data(),out.data(),false,n);
    need(out==expected,"out-of-place/full composition/canary source exact");
    if(phase<3) {
      std::vector<int>alias=input;
      call(threads,alias.data(),alias.data(),phase==1,n);
      for(int k=0;k<covered;++k)need(alias[k]==expected[k],"both exact aliases source publication");
      for(size_t k=covered;k<input.size();++k)need(alias[k]==input[k],"alias tail unchanged");
    }
  }
  for(int start=0;start<covered;start+=tile) {
    std::vector<int>l(tile),r(tile),c(tile);source(input.data()+start,l.data(),tile,1);source(input.data()+start,r.data(),tile,2);source(input.data()+start,c.data(),tile,3);
    int64_t suml=0,sumr=0,prefix=0,energy=0,square=0;
    for(int k=0;k<tile;++k) {
      suml+=l[k];sumr+=r[k];prefix+=l[k];need(prefix==input[start+k],"prefix inverse of L");
      energy+=(int64_t)input[start+k]*c[k];square+=(int64_t)l[k]*l[k];
    }
    need(suml==input[start+tile-1]&&sumr==input[start],"telescoping block sums");need(energy==square&&energy>=0,"R=Ltranspose composition energy");
  }
}
static void fixtures() {
  need(sizeof(int)==4,"source native int32 ABI");
  unsigned cases=0;
  for(int threads: {64,128,256,512,1024}) {
    int tile=4*threads;
    for(int n: {0,1,3,4,tile-1,tile,tile+1,2*tile+7}) {
      std::vector<int>v(n+3);for(size_t k=0;k<v.size();++k)v[k]=(int)((k*811+37)%2003)-1001;
      case_check(threads,v,n);++cases;
    }
    for(int position: {0,1,3,4,tile-2,tile-1,tile,tile+3}) {
      std::vector<int>v(2*tile+3,0);v[position]=1;case_check(threads,v,2*tile);++cases;
    }
    std::vector<int>constant(2*tile+3,7);case_check(threads,constant,2*tile);++cases;
    // Demonstrate why literal ascending in-place OMP-left is not authoritative.
    std::vector<int>old(tile),original(tile),want(tile);
    for(int k=0;k<tile;++k)old[k]=original[k]=k%17;
    for(int k=1;k<tile;++k)old[k]-=old[k-1];
    source(original.data(),want.data(),tile,1);need(old!=want,"race/alias-left legacy difference exposed");
  }
  printf("{\"fixtures\":\"PASS\",\"block_sizes\":5,\"cases\":%u,\"both_aliases\":true,\"algebra_energy_prefix_sums\":true}\n",cases);
}
static unsigned round_n(unsigned requested,unsigned block){unsigned tile=4*block;return (requested+tile-1)/tile*tile;}
static FILE *open_state(const char *dir,unsigned phase,unsigned block,unsigned requested,unsigned repeat) {
  char path[4096];need(snprintf(path,sizeof path,"%s/b%u-p%u.bin",dir,block,phase)<(int)sizeof path,"state path");
  FILE *f=fopen(path,"rb");need(f,"state open");
  uint32_t h[8],expected[8]={0x41444a31,1,phase,block,requested,round_n(requested,block),repeat,4};
  need(fread(h,sizeof h,1,f)==1&&!memcmp(h,expected,sizeof h),"state header/requested/rounding/reps");return f;
}
static void close_state(FILE *f){need(fgetc(f)==EOF&&!ferror(f),"exact state length");need(fclose(f)==0,"close state");}
int main(int argc,char **argv) {
  if(argc==2&&!strcmp(argv[1],"--fixtures")){fixtures();return 0;}
  if(argc==3&&!strcmp(argv[1],"--guard")) {
    int data[256]={};int which=atoi(argv[2]);call(64,which==1?nullptr:data,which==2?nullptr:data,true,which==0?-1:256);return 2;
  }
  if(argc!=4){fprintf(stderr,"usage: accuracy --fixtures | dir requested repeat\n");return 2;}
  const char *dir=argv[1];unsigned requested=strtoul(argv[2],nullptr,10),repeat=strtoul(argv[3],nullptr,10);need(requested&&requested<=2147479552u&&repeat,"valid validation args");
  unsigned blocks[5]={64,128,256,512,1024};uint64_t prefix_hash[5]={};
  FILE *input=open_state(dir,0,1024,requested,repeat);uint64_t hash=14695981039346656037ULL;
  // Stream the one actual largest input; other native inputs are proven exact
  // prefixes through receipts and full actual-word pattern scans in main.
  std::vector<int>chunk(4096);unsigned cursor=0,total=round_n(requested,1024);
  while(cursor<total) {
    unsigned count=std::min(4096u,total-cursor);need(fread(chunk.data(),4,count,input)==count,"actual input payload");
    for(unsigned k=0;k<count;++k) {
      unsigned at=cursor+k;need(chunk[k]==(int)(at%17),"every actual canonical input value");hash^=(uint32_t)chunk[k];hash*=1099511628211ULL;
      for(int b=0;b<5;++b)if(at+1==round_n(requested,blocks[b]))prefix_hash[b]=hash;
    }
    cursor+=count;
  }
  close_state(input);uint64_t outputs=0;
  for(int bi=0;bi<5;++bi) {
    unsigned block=blocks[bi],n=round_n(requested,block),tile=4*block;
    char meta[4096];snprintf(meta,sizeof meta,"%s/input-%u.json",dir,block);FILE *m=fopen(meta,"rb");need(m,"input receipt");
    char text[2048]={};size_t bytes=fread(text,1,sizeof text-1,m);need(bytes>0&&fclose(m)==0,"input receipt payload");
    char wanted[256];snprintf(wanted,sizeof wanted,"\"fnv1a32_words\":\"%016llx\"",(unsigned long long)prefix_hash[bi]);need(strstr(text,wanted)&&strstr(text,"\"pattern_i_mod_17_exact\":true"),"all actual variant input hashes");
    snprintf(wanted,sizeof wanted,"\"rounded\":%u",n);need(strstr(text,wanted),"input rounded receipt");
    snprintf(wanted,sizeof wanted,"\"repeat\":%u",repeat);need(strstr(text,wanted),"input repeat receipt");
    std::vector<int>in(tile),source_expected(tile),out(tile);
    for(unsigned phase=1;phase<=3;++phase) {
      FILE *f=open_state(dir,phase,block,requested,repeat);
      for(unsigned start=0;start<n;start+=tile) {
        for(unsigned k=0;k<tile;++k)in[k]=(start+k)%17;
        source(in.data(),source_expected.data(),tile,phase);
        need(fread(out.data(),4,tile,f)==tile,"actual complete output block");
        for(unsigned k=0;k<tile;++k) {
          need(out[k]==source_expected[k],"full actual source CPU exact");
          need(out[k]==independent(in.data(),k,tile,phase),"full actual independent integer matrix/composition exact");
        }
        outputs+=tile;
      }
      close_state(f);
    }
  }
  printf("{\"validation\":\"PASS\",\"requested\":%u,\"repetitions\":%u,\"all_5_blocks\":true,\"canonical_input_values\":%u,\"actual_output_values\":%llu,\"source_bit_exact\":true,\"independent_algebra_exact\":true,\"timed_alias_final_included\":true}\n",requested,repeat,total,(unsigned long long)outputs);
}
