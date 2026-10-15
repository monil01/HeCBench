#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <climits>
#include <initializer_list>
#include "../kernels.h"
#include "../source_reference.h"
#include "../../atomicIntrinsics-cuda/reference.h"
#undef min
#undef max

static unsigned long long checks=0;
static void require(bool ok,const char* why) {
  ++checks; if(!ok) { std::fprintf(stderr,"FAIL %s (%llu)\n",why,checks); std::exit(1); }
}
static int64_t signed_value(uint32_t x) {
  return (x&UINT32_C(0x80000000)) ? int64_t(x)-INT64_C(4294967296) : x;
}
static uint32_t prefix_xor(uint64_t n) { // XOR 0..n-1 by groups of four.
  if(!n) return 0;
  uint64_t k=n-1;
  switch(k%4) { case 0:return uint32_t(k); case 1:return 1; case 2:return uint32_t(k+1); default:return 0; }
}
// Independently derived algebra, never calls production or word/shift helpers.
// Ring arithmetic uses 128-bit totals before projection; comparison uses Z.
static void algebra(uint32_t* v,uint64_t len,uint64_t calls,bool is_signed) {
  if(!len || !calls) return;
  __uint128_t steps=__uint128_t(len)*calls;
  v[0]=uint32_t(__uint128_t(v[0])+10*steps);
  v[1]=uint32_t(__uint128_t(v[1])-10*steps);
  int64_t high=int64_t(len-1);
  int64_t oldmax=is_signed?signed_value(v[2]):int64_t(v[2]);
  int64_t oldmin=is_signed?signed_value(v[3]):int64_t(v[3]);
  if(high>oldmax) v[2]=uint32_t(high);
  if(oldmin>0) v[3]=0;
  uint32_t andmask=1;
  // For bit b>=1, (2*i+7)[b] == (i+3)[b-1]. All terms have bit0.
  for(unsigned b=1;b<32;++b) {
    uint64_t period=UINT64_C(1)<<b, half=period/2, residue=3%period;
    if(residue>=half && len<=period-residue) andmask|=uint32_t(UINT64_C(1)<<b);
  }
  v[4]&=andmask;
  unsigned width=len<32?unsigned(len):32;
  v[5]|=uint32_t((UINT64_C(1)<<width)-1);
  if(calls%2) v[6]^=prefix_xor(len);
  unsigned mod18=unsigned(steps%18), mod138=unsigned(steps%138);
  if(v[7]>17) v[7]=unsigned((steps-1)%18);
  else v[7]=(v[7]+mod18)%18;
  if(v[8]>137) v[8]=unsigned((137+138-unsigned((steps-1)%138))%138);
  else v[8]=(v[8]+138-mod138)%138;
}

static void fixtures() {
  // Run unmodified upstream CPU reference only in its defined shift domain.
  int literal[9]={0,0,-256,256,255,0,255,0,0};
  unsigned int literal_u[9]={0,0,0xffffff00U,256,255,0,255,0,0};
  testKernelSerial(literal,31);testKernelSerial(literal_u,31);
  computeGold(literal,31);computeGold(literal_u,31);
  // Exhaust every small length including tails; wrap/signed comparison/bit31;
  // all initial inc/dec cycle states, and out-of-range unsigned alias states.
  for(unsigned kind=0;kind<2;++kind) for(size_t n=0;n<=600;++n) {
    int s[9]; unsigned int u[9]; uint32_t expected[9];
    for(unsigned j=0;j<9;++j) {
      uint32_t x=uint32_t(n*UINT64_C(2654435761)+j*UINT64_C(2246822519));
      if(j==7) x=uint32_t(n%21);
      if(j==8) x=uint32_t(n%141);
      s[j]=word(x,s); u[j]=x; expected[j]=x;
    }
    unsigned calls=unsigned(n%7+1);
    algebra(expected,n,calls,kind==0);
    for(unsigned c=0;c<calls;++c) {
      if(kind==0) testKernelSerial(s,n); else testKernelSerial(u,n);
    }
    for(unsigned j=0;j<9;++j) require(expected[j]==(kind==0?uint32_t(s[j]):u[j]),"algebra/tail/alias fixture");
    // Source CPU contract's valid starting inc/dec state domain.
    int ss[9]={0,0,-256,256,255,0,255,0,0};
    unsigned int uu[9]={0,0,UINT32_C(0xffffff00),256,255,0,255,0,0};
    int ps[9]; unsigned int pu[9]; std::memcpy(ps,ss,sizeof ps);std::memcpy(pu,uu,sizeof pu);
    sourceGold(ss,n,calls); sourceGold(uu,n,calls);
    for(unsigned c=0;c<calls;++c) {testKernelSerial(ps,n);testKernelSerial(pu,n);}
    require(std::memcmp(ss,ps,sizeof ss)==0,"literal signed source CPU");
    require(std::memcmp(uu,pu,sizeof uu)==0,"literal unsigned source CPU");
  }
  // Adversarial full-word alias interpretations: negative signed inc/dec must
  // be viewed as uint32, as in CUDA's unsigned pointer cast.
  for(uint32_t x: {UINT32_C(0x80000000),UINT32_C(0xffffffff),UINT32_C(17),UINT32_C(137)}) {
    int a[9]={INT_MAX,INT_MIN,INT_MIN,INT_MAX,-1,0,-1,word(x,(int*)nullptr),word(x,(int*)nullptr)};
    uint32_t e[9];for(unsigned j=0;j<9;++j)e[j]=uint32_t(a[j]);
    algebra(e,257,3,true);
    for(int c=0;c<3;++c)testKernelSerial(a,257);
    for(unsigned j=0;j<9;++j)require(uint32_t(a[j])==e[j],"wrap and negative alias");
  }
  // Independent operator identities and wide arithmetic beyond signed32.
  for(uint64_t n=0;n<4096;++n) {
    uint32_t brute=0; for(uint64_t j=0;j<n;++j)brute^=uint32_t(j);
    require(brute==prefix_xor(n),"xor four-term cancellation");
  }
  uint32_t wide[9]={0,0,0xffffff00U,256,255,0,255,0,0};
  algebra(wide,UINT64_C(1)<<27,101,true);
  require(wide[0]==UINT32_C(2415919104) && wide[1]==UINT32_C(1879048192),"135559905280 projected sum");
  require(wide[7]==uint64_t((UINT64_C(1)<<27)*101)%18,"increment cycle");
  std::printf("PASS independent algebra/source fixtures checks=%llu\n",checks);
}

static void actual(const char* path,unsigned exponent,unsigned repeat) {
  FILE* f=std::fopen(path,"rb"); require(f!=nullptr,"open capture");
  uint32_t captured[4][9];require(std::fread(captured,sizeof captured,1,f)==1,"all 36 fields");
  require(std::fgetc(f)==EOF,"no trailing bytes");require(std::fclose(f)==0,"close capture");
  uint64_t len=UINT64_C(1)<<exponent;
  // Literal source CPU loops for all fields, both correctness and timed finals.
  int signed_state[9]={0,0,-256,256,255,0,255,0,0};
  unsigned int unsigned_state[9]={0,0,0xffffff00U,256,255,0,255,0,0};
  sourceGold(signed_state,len,1);sourceGold(unsigned_state,len,1);
  for(unsigned j=0;j<9;++j) {
    require(uint32_t(signed_state[j])==captured[0][j],"actual signed source correctness");
    require(unsigned_state[j]==captured[2][j],"actual unsigned source correctness");
  }
  sourceGold(signed_state,len,repeat);sourceGold(unsigned_state,len,repeat);
  for(unsigned j=0;j<9;++j) {
    require(uint32_t(signed_state[j])==captured[1][j],"actual signed source timed");
    require(unsigned_state[j]==captured[3][j],"actual unsigned source timed");
  }
  for(unsigned kind=0;kind<2;++kind) for(unsigned stage=0;stage<2;++stage) {
    uint32_t expected[9]={0,0,0xffffff00U,256,255,0,255,0,0};
    algebra(expected,len,stage?uint64_t(repeat)+1:1,kind==0);
    for(unsigned j=0;j<9;++j)require(expected[j]==captured[kind*2+stage][j],"actual independent exact algebra");
  }
  std::printf("PASS full actual source CPU + independent wide/ring algebra: 36 fields len=%llu repeat=%u checks=%llu\n",(unsigned long long)len,repeat,checks);
}
int main(int argc,char**argv) {
  if(argc==1) fixtures();
  else if(argc==4) {
    unsigned e=unsigned(std::strtoul(argv[2],nullptr,10)),r=unsigned(std::strtoul(argv[3],nullptr,10));
    require(e>=8 && e<=31 && r>0,"validator shape"); actual(argv[1],e,r);
  } else return 1;
  return 0;
}
