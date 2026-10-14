// Test-only source oracle plus independently expressed mathematical classifier.
// Original OMP file is read, never rewritten. No -fopenmp or runtime is used;
// unused original driver/offload functions are removed by --gc-sections.
#include <omp.h>
#include <vector>
#include <array>
#include <cassert>
#include <limits>
#define main production_main
#include "main.cpp"
#undef main
namespace original {
#define main source_main
#include "../fpc-omp/main.cpp"
#undef main
}

static void require(bool yes, const char* message) {
  if (!yes) { fprintf(stderr, "FAIL: %s\n", message); exit(1); }
}

struct Decision { unsigned bytes; unsigned pattern; std::array<bool,7> mask; };
static Decision oracle(ulong word) {
  // Mathematical two's-complement magnitude and base-256 digits. Deliberately
  // no production my_abs/f1..f7, bit masks, or compression helper here.
  const uint64_t low = word % 4294967296ULL;
  const uint64_t magnitude = low < 2147483648ULL ? low : 4294967296ULL-low;
  const uint64_t a = low % 65536, b = low / 65536;
  const uint64_t d0 = low % 256, d1 = low / 256 % 256;
  const uint64_t d2 = low / 65536 % 256, d3 = low / 16777216;
  std::array<bool,7> predicates = {{word == 0, magnitude <= 255,
    magnitude <= 65535, a == 0, a <= 255 && b <= 255,
    d0 == d1 && d0 == d2 && d0 == d3, true}};
  const unsigned sizes[7] = {1,1,2,2,2,1,4};
  for (unsigned k = 0; k != 7; ++k)
    if (predicates[k]) return {sizes[k], k, predicates};
  abort();
}

// Intentionally undefined ORIGINAL expression, kept ONLY as a host-codegen
// witness. Never used by production or sanitizer tests. The optimized native
// build records its x86 shl assembly and checks all 256 possible draw residues.
#ifndef FPC_SANITIZED
__attribute__((noinline)) unsigned char original_shift(unsigned draw) {
  return 0xFF << (draw % 256);
}
#endif

static void one(ulong word, uint64_t* histogram) {
  const Decision d = oracle(word);
  ++histogram[d.pattern];
  ulong temp = word;
  require(FPCCompress(&temp,1) == d.bytes, "CPU per-word mathematics");
  require(original::FPCCompress(&temp,1) == d.bytes, "original CPU per-word mathematics");
  typedef unsigned (*Fn)(ulong,bool*);
  const Fn ours[] = {f1,f2,f3,f4,f5,f6,f7};
  const Fn refs[] = {original::f1,original::f2,original::f3,original::f4,
    original::f5,original::f6,original::f7};
  const unsigned sizes[] = {1,1,2,2,2,1,4};
  for (unsigned k=0;k<7;++k) {
    bool m=false, r=false;
    require(ours[k](word,&m)==sizes[k] && refs[k](word,&r)==sizes[k] &&
      m==d.mask[k] && r==m, "all seven pattern masks/sizes");
    m=true; ours[k](word,&m);
    require(m, "source mask must never be cleared");
  }
}

static void fixtures() {
  uint64_t histogram[7] = {};
  std::vector<ulong> values;
  for (ulong x=0;x<65536;++x) {
    values.push_back(x);
    values.push_back(static_cast<uint32_t>(0u-static_cast<uint32_t>(x)));
    values.push_back(x*65536);
    values.push_back(0x8000000000000000UL+x);
    values.push_back(x*65537);
  }
  for (ulong b=0;b<256;++b) values.push_back(b*0x01010101UL);
  const ulong boundaries[] = {0,1,255,256,65535,65536,0x7fffffffUL,
    0x80000000UL,0x80000001UL,0xffffffffUL,0x100000000UL,ULONG_MAX,
    0xff00ffUL,0x00ff00feUL,0xffff00ffUL,0x01000100UL};
  for (ulong x: boundaries) values.push_back(x);
  // Wider-bit deterministic fixture stream, independent of production libc RNG.
  uint64_t state=0x123456789abcdefUL;
  for (unsigned i=0;i<100000;++i) {
    state=state*6364136223846793005ULL+1442695040888963407ULL;
    values.push_back(state);
  }
  uint64_t total=0;
  for (ulong x: values) { one(x,histogram); total+=oracle(x).bytes; }
  for (unsigned wgs: {2u,6u,64u,256u}) {
    std::vector<ulong> padded=values;
    while (padded.size()%wgs) padded.push_back(0);
    const unsigned expected=static_cast<unsigned>(total+padded.size()-values.size());
    unsigned a=0,b=0;
    fpc(padded.data(),&a,static_cast<int>(padded.size()),wgs);
    fpc2(padded.data(),&b,static_cast<int>(padded.size()),wgs);
    require(a==expected && b==expected, "complete teams/lanes/shared reductions");
  }
  for (uint64_t h: histogram) require(h!=0,"every first-match pattern covered");
  const unsigned char bytes[] = {0,1,128,255,255,254,253,252};
  ulong* packed=convertBuffer2Array(reinterpret_cast<char*>(const_cast<unsigned char*>(bytes)),8,4);
  require(packed && packed[0]==0xff800100UL && packed[1]==0xfcfdfeffUL,
    "little-endian packing and zero upper word bits");
  free(packed);
  require(!convertBuffer2Array(nullptr,3,4) && !convertBuffer2Array(nullptr,4,8),
    "packing invalid-size guards");
  for(unsigned i=0;i<256;++i) {
    const unsigned residue=i%32;
    const unsigned byte=residue<8 ? (256-(1u<<residue)) : 0;
    require(source_byte(i)==byte,"independent shift formula");
#ifndef FPC_SANITIZED
    require(original_shift(i)==byte,"original x86 variable-shift witness");
#endif
  }
  require(my_abs(INT_MIN)==2147483648u && my_abs(-1)==1 && my_abs(INT_MAX)==2147483647u,
    "defined unsigned magnitude including INT_MIN");
  // Exact modulo-2^32 reduction law, including overflow not reached by default.
  unsigned wrapped=UINT_MAX-3;
  wrapped+=4; require(wrapped==0,"unsigned atomic wrap contract");
  printf("fixtures PASS: %zu words; all 7 first-match patterns; LP64=%zu; histogram",
    values.size(),sizeof(ulong));
  for(auto h:histogram) printf(" %llu",static_cast<unsigned long long>(h));
  printf("\n");
}

static void full(const char* dir) {
  const std::string prefix=std::string(dir)+"/";
  FILE* fp=fopen((prefix+"values.bin").c_str(),"rb");
  require(fp!=nullptr,"read actual standard packed values");
  std::vector<ulong> words(4194304);
  require(fread(words.data(),sizeof(ulong),words.size(),fp)==words.size() &&
    fgetc(fp)==EOF,"full original word count");
  require(fclose(fp)==0,"close words");
  fp=fopen((prefix+"input.bin").c_str(),"rb");
  require(fp!=nullptr,"read actual full original RNG allocation");
  uint64_t total=0, histogram[7]={};
  std::array<unsigned char,65536> buffer;
  size_t offset=0;
  srand(2);
  while(size_t n=fread(buffer.data(),1,buffer.size(),fp)) {
    for(size_t j=0;j<n;++j,++offset) {
      const unsigned draw=static_cast<unsigned>(rand());
      const unsigned residue=(draw%256)%32;
      const unsigned expected=residue<8 ? (256-(1u<<residue)) : 0;
      require(buffer[j]==expected,"every original seed2 RNG draw/fixed shift byte");
#ifndef FPC_SANITIZED
      require(buffer[j]==original_shift(draw),"full original host shift byte");
#endif
      if(offset<16777216) {
        const unsigned pos=offset%4;
        const uint64_t divisor=pos==0?1:pos==1?256:pos==2?65536:16777216;
        require((words[offset/4]/divisor)%256==buffer[j],"every packed byte");
      }
    }
  }
  require(!ferror(fp) && offset==67108864 && fclose(fp)==0,"all 67108864 RNG bytes consumed");
  for(ulong x:words) {
    require(x<=UINT_MAX,"packed upper32 bits remain zero");
    Decision d=oracle(x); total+=d.bytes; ++histogram[d.pattern];
  }
  const unsigned source=original::FPCCompress(words.data(),static_cast<unsigned>(words.size()));
  require(source==total,"full original source CPU versus independent mathematics");
  printf("full source/math/RNG/packing PASS: draws=%zu words=%zu compressed_bytes=%llu source=%u histogram",
    offset,words.size(),static_cast<unsigned long long>(total),source);
  for(auto h:histogram) printf(" %llu",static_cast<unsigned long long>(h));
  printf("\n");
}
int main(int argc,char** argv) {
  fixtures();
  if(argc==2) full(argv[1]);
  else require(argc==1,"verify [standard evidence directory]");
}
