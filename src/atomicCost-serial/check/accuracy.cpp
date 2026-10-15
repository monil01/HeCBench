#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <climits>
#include <cfenv>
#include <vector>
#include "../kernels.h"
#include "../capture.h"
// Generated directly from original OMP, pragma/header stripping only.
void sourceDouble(double*,int,int,int,bool);
void sourceInt(int*,int,int,int,bool);
void sourceFloat(float*,int,int,int,bool);
static uint64_t checks=0;
static void require(bool ok,const char* what) {
  ++checks;if(!ok){std::fprintf(stderr,"FAIL %s check=%llu\n",what,(unsigned long long)checks);std::exit(1);}
}
static uint64_t bits(const void* value,unsigned width) {
  uint64_t v=0;std::memcpy(&v,value,width);return v;
}
// Exact integer RNE rounding. This oracle never performs FP addition/cast to
// obtain expected values; no production or source CPU helper is called.
static uint64_t rounded_integer(uint64_t x,unsigned precision) {
  if(!x)return 0;
  unsigned top=0;for(uint64_t t=x;t>>1;t>>=1)++top;
  if(top<precision)return x;
  unsigned shift=top+1-precision;
  uint64_t unit=UINT64_C(1)<<shift,low=x&(unit-1),high=x>>shift;
  if(low>unit/2 || (low==unit/2 && (high&1)))++high;
  return high<<shift;
}
static uint64_t integer_bits(uint64_t x,unsigned precision,unsigned bias) {
  if(!x)return 0;
  unsigned top=0;for(uint64_t t=x;t>>1;t>>=1)++top;
  unsigned fraction=precision-1;
  uint64_t mantissa=top>fraction ? x>>(top-fraction) : x<<(fraction-top);
  return (uint64_t(top+bias)<<fraction)|(mantissa&((UINT64_C(1)<<fraction)-1));
}
static uint64_t expected_bits(uint64_t ones,unsigned family) {
  if(family==2)return uint32_t(ones);
  if(family==3) {
    // Repeated binary32 +1 from0 stalls at2^24 under nearest/even, not a
    // single final rounding of the unbounded count. Standard count<=80.
    if(ones>(UINT64_C(1)<<24))ones=UINT64_C(1)<<24;
    return integer_bits(ones,24,127);
  }
  return integer_bits(ones,53,1023);
}
static uint64_t odd_count(uint64_t tid,unsigned size) {
  return ((tid+1)*size)/2-(tid*size)/2;
}
static void replay(void* data,unsigned family,int size,int n,int repeat,bool wi) {
  if(family==1)sourceDouble(static_cast<double*>(data),size,n,repeat,wi);
  else if(family==2)sourceInt(static_cast<int*>(data),size,n,repeat,wi);
  else sourceFloat(static_cast<float*>(data),size,n,repeat,wi);
}
static void fixture() {
  require(std::fegetround()==FE_TONEAREST,"rounding mode nearest/even");
  for(unsigned size=1;size<=16;++size)for(int n: {1,255,256,257,513})for(int repeat: {1,2,7}) {
    std::vector<double> d(n),ds(n);
    std::vector<int> i(n),is(n);
    std::vector<float> f(n),fs(n);
    for(bool wi: {false,true}) {
      std::fill(d.begin(),d.end(),0.0);std::fill(i.begin(),i.end(),0);std::fill(f.begin(),f.end(),0.0f);
      ds=d;is=i;fs=f;
      for(int r=0;r<repeat;++r) {
        if(wi){wiAtomicOnGlobalMem(d.data(),size,n);wiAtomicOnGlobalMem(i.data(),size,n);wiAtomicOnGlobalMem(f.data(),size,n);}
        else {woAtomicOnGlobalMem(d.data(),size,n);woAtomicOnGlobalMem(i.data(),size,n);woAtomicOnGlobalMem(f.data(),size,n);}
      }
      sourceDouble(ds.data(),size,n,repeat,wi);sourceInt(is.data(),size,n,repeat,wi);sourceFloat(fs.data(),size,n,repeat,wi);
      require(std::memcmp(d.data(),ds.data(),n*8)==0,"sourceCPU double fixture");
      require(std::memcmp(i.data(),is.data(),n*4)==0,"sourceCPU int fixture");
      require(std::memcmp(f.data(),fs.data(),n*4)==0,"sourceCPU float fixture");
      for(int t=0;t<n;++t) {
        uint64_t ones=odd_count(t,size)*repeat;
        require(bits(&d[t],8)==expected_bits(ones,1),"independent exact double count");
        require(bits(&i[t],4)==expected_bits(ones,2),"independent exact int count");
        require(bits(&f[t],4)==expected_bits(ones,3),"independent exact float count");
      }
    }
  }
  // Known per-lane arbitrary starting values, ties and wrapping. No one-shot
  // real sum is substituted for original sequential rounding.
  for(unsigned size=1;size<=16;++size) {
    const int n=257,repeat=5;
    for(bool wi:{false,true}) {
      std::vector<double> d(n),ds(n);std::vector<float> f(n),fs(n);std::vector<int> v(n),vs(n);
      std::vector<uint64_t> de(n),fe(n);std::vector<uint32_t> ie(n);
      for(int t=0;t<n;++t) {
        uint64_t dx=(UINT64_C(1)<<53)+(t%4)*2;
        uint64_t fx=(UINT64_C(1)<<24)+(t%4)*2;
        uint32_t ix=t%2?uint32_t(INT_MAX-2):UINT32_C(0xfffffffe);
        uint64_t db=integer_bits(dx,53,1023);uint32_t fb=uint32_t(integer_bits(fx,24,127));
        std::memcpy(&d[t],&db,8);std::memcpy(&f[t],&fb,4);std::memcpy(&v[t],&ix,4);
        uint64_t ones=odd_count(t,size)*repeat;
        de[t]=dx;fe[t]=fx;ie[t]=uint32_t(uint64_t(ix)+ones);
        for(uint64_t j=0;j<ones;++j){de[t]=rounded_integer(de[t]+1,53);fe[t]=rounded_integer(fe[t]+1,24);}
      }
      ds=d;fs=f;vs=v;
      for(int r=0;r<repeat;++r) {
        if(wi){wiAtomicOnGlobalMem(d.data(),size,n);wiAtomicOnGlobalMem(f.data(),size,n);wiAtomicOnGlobalMem(v.data(),size,n);}
        else{woAtomicOnGlobalMem(d.data(),size,n);woAtomicOnGlobalMem(f.data(),size,n);woAtomicOnGlobalMem(v.data(),size,n);}
      }
      sourceDouble(ds.data(),size,n,repeat,wi);sourceFloat(fs.data(),size,n,repeat,wi);sourceInt(vs.data(),size,n,repeat,wi);
      require(std::memcmp(d.data(),ds.data(),n*8)==0,"double source rounding");
      require(std::memcmp(f.data(),fs.data(),n*4)==0,"float source rounding");
      require(std::memcmp(v.data(),vs.data(),n*4)==0,"int source wrap");
      for(int t=0;t<n;++t){require(bits(&d[t],8)==integer_bits(de[t],53,1023),"independent double RNE");require(bits(&f[t],4)==integer_bits(fe[t],24,127),"independent float RNE");require(bits(&v[t],4)==ie[t],"independent int ring");}
    }
  }
  // Real precision limit, not tolerance patched: 16,777,217 requested unit
  // increments -> 16,777,216 actual binary32, whereas binary64 remains exact.
  float plateau[2]={0,0};
  for(int r=0;r<16777217;++r)wiAtomicOnGlobalMem(plateau,1,2);
  require(bits(&plateau[1],4)==UINT32_C(0x4b800000),"source binary32 plateau");
  require(expected_bits(16777217,3)==UINT32_C(0x4b800000),"independent plateau");
  float zero[2]={-0.0f,-0.0f};wiAtomicOnGlobalMem(zero,1,2);
  require(bits(&zero[0],4)==0 && bits(&zero[1],4)==UINT32_C(0x3f800000),"signed-zero +0/+1");
  // Codec roundtrip for all actual bytes, including NaN/sign/padding-like bits;
  // this is evidence encoding only, not production math.
  for(unsigned width:{4,8})for(unsigned n:{2,4,256,1024}) {
    std::vector<unsigned char> data(size_t(n)*width);
    for(size_t j=0;j<data.size();++j)data[j]=static_cast<unsigned char>((j*73+j/19)%256);
    FILE* out=std::tmpfile();require(out!=nullptr,"codec tempfile");
    require(save_pairs(out,data.data(),n,width),"codec save every byte");std::rewind(out);
    uint64_t pos=0,run=0;unsigned char pair[16];
    while(std::fread(&run,sizeof run,1,out)==1 && run) {
      require(run<=(n-pos)/2,"codec run bounded");require(std::fread(pair,2*width,1,out)==1,"codec pair read");
      for(uint64_t r=0;r<run;++r)for(unsigned b=0;b<2*width;++b)require(data[(pos+2*r)*width+b]==pair[b],"codec all bytes roundtrip");
      pos+=2*run;
    }
    require(pos==n && std::fgetc(out)==EOF,"codec exact full length");require(std::fclose(out)==0,"codec close");
  }
  std::printf("PASS sourceCPU + independent count/ring/integer-RNE/codec fixtures checks=%llu; binary32 limit disclosed\n",(unsigned long long)checks);
}
static void actual(const char* path,int length,int size,int repeat,unsigned family) {
  require(length>0 && size>=1 && size<=16 && length%size==0 && repeat>0 && family>=1 && family<=3,"actual shape args");
  FILE* file=std::fopen(path,"rb");require(file!=nullptr,"capture open");
  char magic[8];uint32_t h[4];uint64_t n=0;
  require(std::fread(magic,8,1,file)==1 && std::memcmp(magic,"ACPAIR1",8)==0,"capture magic");
  require(std::fread(h,sizeof h,1,file)==1 && std::fread(&n,sizeof n,1,file)==1,"capture header");
  unsigned width=family==1?8:4;
  require(h[0]==width && h[1]==unsigned(size) && h[2]==unsigned(repeat) && h[3]==family && n==uint64_t(length/size) && n%2==0,"capture shape/width/type");
  void* source=std::malloc(n*width);require(source!=nullptr,"source CPU full allocation");
  for(unsigned variant=0;variant<2;++variant) {
    std::memset(source,0,n*width);replay(source,family,size,int(n),repeat,variant==0);
    uint64_t pos=0,run=0;unsigned char pair[16];
    for(;;) {
      require(std::fread(&run,sizeof run,1,file)==1,"capture run header");
      if(!run)break;
      require(run<=(n-pos)/2,"capture run bounded");
      require(std::fread(pair,2*width,1,file)==1,"capture pair bits");
      for(uint64_t r=0;r<run;++r)for(unsigned lane=0;lane<2;++lane) {
        uint64_t tid=pos+2*r+lane;
        const unsigned char* current=pair+lane*width;
        require(std::memcmp(current,static_cast<unsigned char*>(source)+tid*width,width)==0,"full actual literal source CPU");
        uint64_t ones=odd_count(tid,size)*unsigned(repeat);
        require(bits(current,width)==expected_bits(ones,family),"full actual independent exact bits");
      }
      pos+=2*run;
    }
    require(pos==n,"capture full unsampled length");
  }
  std::free(source);require(std::fgetc(file)==EOF,"capture no trailing bytes");require(std::fclose(file)==0,"capture close");
  std::printf("PASS full actual sourceCPU + independent exact math family=%u size=%d n=%llu arrays=2 words=%llu checks=%llu\n",family,size,(unsigned long long)n,(unsigned long long)(2*n),(unsigned long long)checks);
}
int main(int argc,char**argv) {
  if(argc==1)fixture();
  else if(argc==6)actual(argv[1],std::atoi(argv[2]),std::atoi(argv[3]),std::atoi(argv[4]),unsigned(std::atoi(argv[5])));
  else return 1;
  return 0;
}
