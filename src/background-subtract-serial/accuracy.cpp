#include "kernel.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include "reference.h"

static std::uint64_t checks=0,failures=0,unsupported=0,ideal_boundary=0;
static void require(bool ok,const char* what) {
  ++checks;
  if (!ok && failures++<8) std::fprintf(stderr,"FAIL %s check%llu\n",what,(unsigned long long)checks);
}
// Validation-only exact dyadic arithmetic. Constants are the bit-exact binary64
// source literals. Products and sums are independently rounded nearest/even to
// 53 bits; the threshold is then rounded to24bits and truncated to a byte.
// Signed128 integers avoid production floating arithmetic; no precision change
// is made to the source kernel. This models quantized source math, not an ideal
// unquantized background estimator or a tolerance around a different formula.
using I128=__int128;
using U128=unsigned __int128;
static I128 round_bits(I128 v,int precision) {
  bool negative=v<0;
  U128 a=negative?U128(-v):U128(v), temp=a;
  int bits=0;
  if (temp>>64) { temp>>=64; bits+=64; }
  if (temp>>32) { temp>>=32; bits+=32; }
  if (temp>>16) { temp>>=16; bits+=16; }
  if (temp>>8) { temp>>=8; bits+=8; }
  if (temp>>4) { temp>>=4; bits+=4; }
  if (temp>>2) { temp>>=2; bits+=2; }
  if (temp>>1) { temp>>=1; ++bits; }
  if (temp) ++bits;
  if (bits>precision) {
    int shift=bits-precision;
    U128 q=a>>shift, tail=a- (q<<shift), half=U128(1)<<(shift-1);
    if (tail>half || (tail==half && (q&1))) ++q;
    a=q<<shift;
  }
  return negative?-I128(a):I128(a);
}
static bool math_pixel(unsigned x,unsigned x1,unsigned x2,unsigned& b,unsigned& t,unsigned& mask) {
  const I128 scale=I128(1)<<56;
  const I128 c92=I128(8286623314361713ULL)*8;
  const I128 c08=I128(5764607523034235ULL);
  const I128 c24=I128(1080863910568919ULL)*16;
  int d1=int(x)-int(x1),d2=int(x)-int(x2);
  // Equivalent interval geometry, not the source abs/or test.
  bool still=d1>=-int(t) && d1<=int(t) && d2>=-int(t) && d2<=int(t);
  mask=still?0:255;
  if (!still) return true;
  unsigned before=b;
  I128 bg=round_bits(round_bits(c92*b,53)+round_bits(c08*x,53),53);
  b=unsigned(bg/scale);
  // Exact decimal convex combination, separately diagnosed at truncation edges.
  if (b!=(23*before+2*x)/25) ++ideal_boundary;
  I128 th=round_bits(round_bits(c92*t,53)+round_bits(c24*(int(x)-int(b)),53),53);
  th=round_bits(th,24);
  if (th<20*scale) th=20*scale;
  if (th>=256*scale) ++unsupported;
  t=unsigned(th/scale)%256;
  return true;
}

struct IndependentMT {
  std::uint32_t s[624];
  int at=624;
  IndependentMT() {
    s[0]=123;
    for (int i=1;i<624;++i) s[i]=1812433253U*(s[i-1]^(s[i-1]>>30))+i;
  }
  std::uint32_t next() {
    if (at==624) {
      for (int i=0;i<624;++i) {
        std::uint32_t v=(s[i]&0x80000000U)|(s[(i+1)%624]&0x7fffffffU);
        s[i]=s[(i+397)%624]^(v>>1)^((v&1)?0x9908b0dfU:0);
      }
      at=0;
    }
    std::uint32_t v=s[at++];
    v^=v>>11; v^=(v<<7)&0x9d2c5680U; v^=(v<<15)&0xefc60000U; v^=v>>18;
    return v;
  }
  unsigned char byte() { return next()>>24; }
};

static void fixtures() {
  // Exhaustive Bn/Img byte pairs at multiple thresholds and motion boundaries.
  const unsigned thresholds[]={0,1,19,20,127,128,200,255};
  std::vector<unsigned char> x,x1,x2,b,t,goldb,goldt,goldmask,mask;
  for (unsigned oldb=0;oldb<256;++oldb) for (unsigned image=0;image<256;++image)
    for (unsigned oldt:thresholds) {
      unsigned mb=oldb,mt=oldt,mm;
      if (!math_pixel(image,image,image,mb,mt,mm)) continue;
      x.push_back(image);x1.push_back(image);x2.push_back(image);
      b.push_back(oldb);t.push_back(oldt);goldb.push_back(mb);goldt.push_back(mt);goldmask.push_back(mm);
    }
  for (unsigned oldt:thresholds) for (unsigned image=0;image<256;++image)
    for (int delta=-256;delta<=256;++delta) {
      int neighbor=int(image)+delta;
      if (neighbor<0 || neighbor>255) continue;
      unsigned mb=image,mt=oldt,mm;
      if (!math_pixel(image,neighbor,image,mb,mt,mm)) continue;
      x.push_back(image);x1.push_back(neighbor);x2.push_back(image);
      b.push_back(image);t.push_back(oldt);goldb.push_back(mb);goldt.push_back(mt);goldmask.push_back(mm);
    }
  mask.resize(x.size());
  std::vector<unsigned char> splitb=b,splitt=t,refb=b,reft=t;
  findMovingPixels(x.size(),x.data(),x1.data(),x2.data(),t.data(),mask.data());
  updateBackground(x.size(),x.data(),mask.data(),splitb.data());
  updateThreshold(x.size(),x.data(),mask.data(),splitb.data(),splitt.data());
  merge(x.size(),x.data(),x1.data(),x2.data(),t.data(),b.data());
  merge_ref(x.size(),x.data(),x1.data(),x2.data(),reft.data(),refb.data());
  for (std::size_t j=0;j<x.size();++j) {
    require(b[j]==goldb[j] && t[j]==goldt[j],"exact dyadic independent update");
    require(splitb[j]==b[j] && splitt[j]==t[j],"split/merged equivalence");
    require(refb[j]==b[j] && reft[j]==t[j],"literal original source CPU");
    require(mask[j]==goldmask[j],"independent interval moving mask");
  }
  double constants[3]={.92,.08,.24};std::uint64_t bits[3];
  std::memcpy(bits,constants,sizeof bits);
  require(bits[0]==0x3fed70a3d70a3d71ULL && bits[1]==0x3fb47ae147ae147bULL &&
          bits[2]==0x3fceb851eb851eb8ULL,"exact source literal bit proof");
  IndependentMT rng;std::mt19937 standard(123);std::uniform_int_distribution<int> bytes(0,255);
  for (int i=0;i<1000000;++i) require(rng.byte()==bytes(standard),"independent MT/Lemire byte draw");
  unsigned cb=0,ct=255,cm;
  require(math_pixel(255,255,255,cb,ct,cm) && cb==20 && ct==35,
          "defined wrap source conversion: background20 threshold291 stored35");
  std::printf("Fixtures pixels=%zu unsupported-source-domain=%llu exact-decimal-boundary-differences=%llu\n",
    x.size(),(unsigned long long)unsupported,(unsigned long long)ideal_boundary);
}

static void read_exact(FILE* f,void* p,std::size_t n) {
  if (std::fread(p,1,n,f)!=n) { std::fprintf(stderr,"Truncated capture\n"); std::exit(2); }
}
static int actual(const char* path) {
  FILE* f=std::fopen(path,"rb");
  if (!f) { std::perror(path); return 2; }
  std::uint32_t h[6];read_exact(f,h,sizeof h);
  require(h[0]==0x42475331 && h[1]==1 && h[2]>0 && h[3]>0 && h[4]<=1 && h[5]>0,"capture header");
  if (failures) {std::fclose(f);return 2;}
  const std::size_t n=std::size_t(h[2])*h[3];
  if (n>100000000 || h[5]>1000000) {std::fclose(f);return 2;}
  std::vector<unsigned char> b(n),t(n),rb(n),rt(n),a(n),a1(n),a2(n),ob(n),ot(n),orb(n),ort(n),m(n);
  read_exact(f,ob.data(),n);read_exact(f,ot.data(),n);
  IndependentMT rng;
  for (std::size_t j=0;j<n;++j) {
    b[j]=rng.byte();t[j]=128;
    require(ob[j]==b[j] && ot[j]==128,"all independent initial RNG/Bn/Tn");
  }
  rb=b;rt=t;
  std::vector<unsigned char> storage0(n),storage1(n),storage2(n);
  unsigned char* image=storage0.data();unsigned char* image1=storage1.data();unsigned char* image2=storage2.data();
  std::uint64_t actual_pixels=0,over_before=unsupported;
  for (unsigned step=0;step<h[5];++step) {
    for (std::size_t j=0;j<n;++j) image[j]=rng.byte();
    unsigned char* tmp=image2;image2=image1;image1=image;image=tmp;
    if (step<2) continue;
    std::uint32_t tag;read_exact(f,&tag,sizeof tag);require(tag==step,"every actual frame number");
    read_exact(f,a.data(),n);read_exact(f,a1.data(),n);read_exact(f,a2.data(),n);
    read_exact(f,ob.data(),n);read_exact(f,ot.data(),n);read_exact(f,orb.data(),n);read_exact(f,ort.data(),n);
    if (!h[4]) read_exact(f,m.data(),n);
    merge_ref(n,image,image1,image2,rt.data(),rb.data());
    for (std::size_t j=0;j<n;++j) {
      require(a[j]==image[j] && a1[j]==image1[j] && a2[j]==image2[j],"all actual delayed frame RNG order");
      unsigned mb=b[j],mt=t[j],mm;
      bool valid=math_pixel(image[j],image1[j],image2[j],mb,mt,mm);
      require(valid,"actual source conversion defined");
      b[j]=mb;t[j]=mt;
      require(ob[j]==mb && ot[j]==mt,"all actual independent dyadic Bn/Tn");
      require(ob[j]==rb[j] && ot[j]==rt[j] && orb[j]==rb[j] && ort[j]==rt[j],"all actual literal source CPU and native reference");
      if (!h[4]) require(m[j]==mm,"all actual independent moving masks");
    }
    actual_pixels+=n;
    if (step%10==2) std::printf("actual merged%u step%u/%u pixels%llu\n",h[4],step,h[5],(unsigned long long)actual_pixels);
  }
  require(std::fgetc(f)==EOF && !std::ferror(f),"exact frame count/length/readstatus");
  require(std::fclose(f)==0,"capture close");
  std::printf("source out-of-byte casts explicitly defined=%llu\n",(unsigned long long)(unsupported-over_before));
  std::printf("actual merged%u pixels=%llu full source/RNG/independent math\n",h[4],(unsigned long long)actual_pixels);
  return 0;
}
int main(int argc,char** argv) {
  std::setvbuf(stdout,nullptr,_IOLBF,0);
  if (argc==1) fixtures();
  else if (argc==3 && std::strcmp(argv[1],"--check")==0) {if (actual(argv[2]))return 2;}
  else if (argc==2 && std::strcmp(argv[1],"--wrapped-threshold")==0) {
    unsigned char x=255,b=0,t=255;merge(1,&x,&x,&x,&t,&b);
    require(b==20 && t==35,"production defined source low-byte conversion");
  } else return 2;
  std::printf("%s checks=%llu failures=%llu source-unsupported=%llu decimal-boundary-differences=%llu\n",
    failures?"FAIL":"PASS",(unsigned long long)checks,(unsigned long long)failures,
    (unsigned long long)unsupported,(unsigned long long)ideal_boundary);
  return failures?1:0;
}
