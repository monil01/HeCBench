#define main benchmark_main
#include "main.cpp"
#undef main
#include <algorithm>
#include <vector>

static void need(bool yes,const char* why){if(!yes){std::fprintf(stderr,"FAIL split actual %s\n",why);std::exit(1);}}
struct IndependentRng {
  std::uint32_t ring[344];std::uint64_t pos=344;
  explicit IndependentRng(unsigned seed){ring[0]=seed;for(int i=1;i<31;++i)ring[i]=16807ULL*ring[i-1]%2147483647;for(int i=31;i<34;++i)ring[i]=ring[i-31];for(int i=34;i<344;++i)ring[i]=ring[i-31]+ring[i-3];}
  unsigned next(){std::uint32_t v=ring[(pos-31)%344]+ring[(pos-3)%344];ring[pos%344]=v;++pos;return v>>1;}
};
static void read(FILE*f,void*p,size_t bytes){need(std::fread(p,1,bytes,f)==bytes,"complete capture");}
static int actual_capture(const char*path){
  static_assert(sizeof(unsigned)==4,"source uint32 ABI");
  FILE*f=std::fopen(path,"rb");need(f,"capture open");std::uint64_t h[8];read(f,h,sizeof(h));
  need(h[0]==0x53504c31&&h[1]==1&&h[2]>0&&h[2]<=INT_MAX&&h[2]%512==0&&h[3]>0&&h[3]<=INT_MAX&&h[4]==512&&h[5]==4&&h[6]==h[3]&&h[7]==4,"original block/stage/call/uint32 domain");
  std::vector<unsigned> input(h[2]),out(h[2]);read(f,input.data(),input.size()*4);read(f,out.data(),out.size()*4);
  need(std::fgetc(f)==EOF&&!std::ferror(f),"exact EOF");need(std::fclose(f)==0,"capture close");
  IndependentRng known(1);need(known.next()==1804289383,"known glibc sequence");IndependentRng rng(512);
  for(unsigned value:input)need(value==rng.next()%16,"EVERY actual seed512/RNG key");
  for(size_t base=0;base<input.size();base+=512){
    unsigned counts[16]={};for(size_t j=0;j<512;++j)++counts[input[base+j]];
    size_t cursor=base;for(unsigned value=0;value<16;++value)for(unsigned j=0;j<counts[value];++j)need(out[cursor++]==value,"ALL output exact per-block histogram inverse CDF");
    need(cursor==base+512,"block count conservation");
    unsigned source[512];std::memcpy(source,input.data()+base,sizeof(source));
    for(std::uint64_t r=0;r<h[3];++r)split_source_stages(source);
    need(!std::memcmp(source,out.data()+base,sizeof(source)),"ALL source warp/CTA scan/rank/bankscatter phases and persistent repeats");
  }
  need(verify(out.data(),input.data(),128,int(h[2])),"unchanged original complete source verifier");need(split_calls()==0,"artifact checker does not execute production kernel");
  std::printf("PASS ALL actual keys/output/calls n=%llu repeats=%llu independentRNG/histogramCDF/sourcewarpCTA exact\n",(unsigned long long)h[2],(unsigned long long)h[3]);return 0;
}
int main(int argc,char**argv)
{
  if(argc==3&&!std::strcmp(argv[1],"--capture"))return actual_capture(argv[2]);
  if(argc!=1)return 1;
  size_t checks=0;
  unsigned state=512;
  for(int blocks:{1,2,3,17}) for(int kind=0;kind<6;++kind) {
    int n=blocks*512;
    std::vector<unsigned> data(n),gold;
    for(int i=0;i<n;++i) {
      state=state*1664525u+1013904223u;
      unsigned low=kind==0?0:kind==1?15:kind==2?unsigned(i%16):kind==3?unsigned(15-i%16):state%16;
      // Tag high bits to prove stable ranks, not just sorted low bits.
      data[i]=(unsigned(i)<<4)|low;
    }
    gold=data;
    for(int b=0;b<n;b+=512)
      std::stable_sort(gold.begin()+b,gold.begin()+b+512,
                       [](unsigned a,unsigned b){return (a&15)<(b&15);});
    for(int repeat=0;repeat<5;++repeat) {
      split_blocks(data.data(),n);
      if(data!=gold) return 1;
      checks+=n;
    }
  }
  std::vector<unsigned> native(512),input(512);
  for(int i=0;i<512;++i) native[i]=input[i]=(511-i)%16;
  split_blocks(native.data(),512);
  if(!verify(native.data(),input.data(),128,512)) return 1;
  native[511]=16;
  if(verify(native.data(),input.data(),128,512)) return 1;
  printf("PASS: %zu independent stable-sort tagged-key outputs and native fault rejection\n",checks);
}
