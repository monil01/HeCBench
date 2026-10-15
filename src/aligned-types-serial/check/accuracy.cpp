// Independent byte-placement, packing, alignment, canary, and alias fixtures.
// Includes the native validator for negative/padding-contract tests only.
#define main aligned_types_driver_unused
#include "../main.cpp"
#undef main
#include <cstddef>
#include <cstdint>
#include <vector>

static unsigned checks = 0;
static void require(bool ok, const char *why) {
  ++checks;
  if (!ok) { fprintf(stderr, "Accuracy FAIL: %s\n", why); exit(1); }
}

int main() {
  // Independent ABI specifications: size, required alignment, field-prefix bytes.
  // Native source types have no internal gaps; only uint3_aligned has tail padding.
#define LAYOUT(T,S,A) require(sizeof(T)==S && alignof(T)==A, #T " layout")
  LAYOUT(uchar_misaligned,1,1); LAYOUT(ushort_misaligned,2,2);
  LAYOUT(uchar4_misaligned,4,1); LAYOUT(uchar4_aligned,4,4);
  LAYOUT(uint_aligned,4,4); LAYOUT(uint2_misaligned,8,4);
  LAYOUT(uint2_aligned,8,8); LAYOUT(uint3_misaligned,12,4);
  LAYOUT(uint3_aligned,16,16); LAYOUT(uint4_misaligned,16,4);
  LAYOUT(uint4_aligned,16,16); LAYOUT(uint8_misaligned,32,4);
  LAYOUT(uint8_aligned,32,16);
#undef LAYOUT
#define OFFSET(T,F,N) require(offsetof(T,F)==N, #T "." #F " offset")
  OFFSET(uchar4_misaligned,r,0); OFFSET(uchar4_misaligned,g,1);
  OFFSET(uchar4_misaligned,b,2); OFFSET(uchar4_misaligned,a,3);
  OFFSET(uchar4_aligned,r,0); OFFSET(uchar4_aligned,g,1);
  OFFSET(uchar4_aligned,b,2); OFFSET(uchar4_aligned,a,3);
  OFFSET(uint2_misaligned,l,0); OFFSET(uint2_misaligned,a,4);
  OFFSET(uint2_aligned,l,0); OFFSET(uint2_aligned,a,4);
  OFFSET(uint3_misaligned,r,0); OFFSET(uint3_misaligned,g,4); OFFSET(uint3_misaligned,b,8);
  OFFSET(uint3_aligned,r,0); OFFSET(uint3_aligned,g,4); OFFSET(uint3_aligned,b,8);
  OFFSET(uint4_misaligned,r,0); OFFSET(uint4_misaligned,g,4);
  OFFSET(uint4_misaligned,b,8); OFFSET(uint4_misaligned,a,12);
  OFFSET(uint4_aligned,r,0); OFFSET(uint4_aligned,g,4);
  OFFSET(uint4_aligned,b,8); OFFSET(uint4_aligned,a,12);
  OFFSET(uint8_misaligned,c1,0); OFFSET(uint8_misaligned,c2,16);
  OFFSET(uint8_aligned,c1,0); OFFSET(uint8_aligned,c2,16);
#undef OFFSET
  unsigned arrays = 0;
  unsigned long long testedBytes = 0;
  const int counts[] = {0,1,2,15,255,256,257,1031};
  // No typed reference copy here: expected bytes derive independently from
  // field-offset specifications and a mathematical positional generator.
#define FIXTURE(T,P) do { \
  for (int n : counts) for (int pattern=0; pattern<5; ++pattern) { \
    size_t bytes=static_cast<size_t>(n)*sizeof(T), alloc=bytes+64; \
    auto *base=static_cast<unsigned char*>(malloc(alloc)); \
    auto *outbase=static_cast<unsigned char*>(malloc(alloc)); \
    require(base && outbase,"fixture allocation"); \
    auto *in=base+16, *out=outbase+16; \
    require(reinterpret_cast<uintptr_t>(in)%alignof(T)==0,"input alignment"); \
    require(reinterpret_cast<uintptr_t>(out)%alignof(T)==0,"output alignment"); \
    memset(base,0xD3,alloc); memset(outbase,0xD3,alloc); \
    for(size_t j=0;j<bytes;++j) in[j]=pattern==0?0:pattern==1?255: \
      pattern==2?static_cast<unsigned char>(j+1):pattern==3? \
      static_cast<unsigned char>((j*73+19)^(j>>3)):static_cast<unsigned char>(1u<<(j%8)); \
    std::vector<unsigned char> before(in,in+bytes); \
    copyElements(reinterpret_cast<T*>(out),reinterpret_cast<const T*>(in),n); \
    for(size_t j=0;j<alloc;++j) { \
      if(j<16 || j>=bytes+16) require(outbase[j]==0xD3,"tail/leading canary"); \
      else if((j-16)%sizeof(T)<P) { require(outbase[j]==before[j-16],"field byte"); ++testedBytes; } \
    } \
    require(!bytes || memcmp(in,before.data(),bytes)==0,"immutable input"); \
    require(testCPU(reinterpret_cast<T*>(out),reinterpret_cast<T*>(in),n,P)==1,"native validator"); \
    if(n) { out[0]^=1; require(testCPU(reinterpret_cast<T*>(out),reinterpret_cast<T*>(in),n,P)==0,"validator corruption"); out[0]^=1; } \
    if(P<sizeof(T) && n) { out[P]^=0xFF; require(testCPU(reinterpret_cast<T*>(out),reinterpret_cast<T*>(in),n,P)==1,"padding excluded"); } \
    copyElements(reinterpret_cast<T*>(in),reinterpret_cast<const T*>(in),n); \
    for(size_t j=0;j<bytes;++j) if(j%sizeof(T)<P) require(in[j]==before[j],"exact alias"); \
    ++arrays; free(base); free(outbase); \
  } \
} while(0)
  FIXTURE(uchar_misaligned,1); FIXTURE(uchar4_misaligned,4);
  FIXTURE(uchar4_aligned,4); FIXTURE(ushort_misaligned,2);
  FIXTURE(uint_aligned,4); FIXTURE(uint2_misaligned,8);
  FIXTURE(uint2_aligned,8); FIXTURE(uint3_misaligned,12);
  FIXTURE(uint3_aligned,12); FIXTURE(uint4_misaligned,16);
  FIXTURE(uint4_aligned,16); FIXTURE(uint8_misaligned,32); FIXTURE(uint8_aligned,32);
#undef FIXTURE
  for (int a=0;a<=1024;++a) for (int b=1;b<=32;++b) {
    int up=iAlignUp(a,b), down=iAlignDown(a,b);
    require(up>=a && up-a<b && up%b==0,"align up invariant");
    require(down<=a && a-down<b && down%b==0,"align down invariant");
    require(iDivDown(a,b)*b==down,"floor division invariant");
    require(iDivUp(a,b)*b==up,"ceil division invariant");
  }
  // Fixed-width packing truth, not typed assignment repeated as an oracle.
  uint3_aligned tri={0x03020100u,0x87868584u,0xFFFEFDFCu};
  const unsigned char packed[]={0,1,2,3,0x84,0x85,0x86,0x87,0xFC,0xFD,0xFE,0xFF};
  require(memcmp(&tri,packed,12)==0,"little-endian three-field packing fixture");
  printf("Independent accuracy PASS arrays=%u payload_bytes=%llu checks=%u\n",arrays,testedBytes,checks);
}
