#include "capture.h"
#include <cstring>
static uint32_t residual(uint32_t a, uint32_t b) {
  uint32_t d=a-b; return (d<<1) ^ (0u-(d>>31));
}
static uint32_t undo(uint32_t z) { return (z>>1) ^ (0u-(z&1)); }
static unsigned bits(uint32_t v) {
  unsigned b=0; while(v) { ++b; v>>=1; } return b;
}
static bool transfer(FILE* f, void* p, size_t n, bool write) {
  if(!f) return write; // Forecast actual arrays; no file created.
  return write ? fwrite(p,1,n,f)==n : fread(p,1,n,f)==n;
}
bool field_header(FILE* f, Field& h, bool write) {
  uint32_t a[7]={h.n,h.c,h.w,h.h,h.g,h.kind,h.count};
  if(!transfer(f,a,sizeof(a),write)) return false;
  if(!write) h={a[0],a[1],a[2],a[3],a[4],a[5],a[6]};
  return true;
}
bool field_block(FILE* f, uint32_t* a, unsigned count, bool write, uint64_t& bytes) {
  if(!count || count>128) return false;
  unsigned char header[2]={0,32},packed[512]={};
  size_t size=count*4;
  if(write) {
    for(unsigned lanes=1;lanes<=2 && lanes<=count;++lanes) {
      uint32_t max=0;
      for(unsigned i=lanes;i<count;++i) max |= residual(a[i],a[i-lanes]);
      unsigned width=bits(max);
      size_t candidate=lanes*4+((count-lanes)*width+7)/8;
      if(candidate<size) {
        size=candidate; header[0]=lanes; header[1]=width;
      }
    }
  }
  if(!transfer(f,header,2,write)) return false;
  unsigned lanes=header[0],width=header[1];
  if(lanes>2 || lanes>count || width>32 || (!lanes && width!=32)) return false;
  if(!lanes) { bytes+=2+count*4; return transfer(f,a,count*4,write); }
  if(!transfer(f,a,lanes*4,write)) return false;
  size=((count-lanes)*width+7)/8;
  if(write) {
    unsigned bit=0;
    for(unsigned i=lanes;i<count;++i) {
      uint32_t z=residual(a[i],a[i-lanes]);
      for(unsigned j=0;j<width;++j,++bit) packed[bit/8] |= ((z>>j)&1u)<<(bit%8);
    }
  }
  if(!transfer(f,packed,size,write)) return false;
  if(!write) {
    unsigned bit=0;
    for(unsigned i=lanes;i<count;++i) {
      uint32_t z=0;
      for(unsigned j=0;j<width;++j,++bit) z |= uint32_t((packed[bit/8]>>(bit%8))&1u)<<j;
      a[i]=a[i-lanes]+undo(z);
    }
  }
  bytes+=2+lanes*4+size; return true;
}
bool actual_field(FILE* f, const Field& h, const float* a, bool write, uint64_t& bytes) {
  Field wire=h;
  if(!field_header(f,wire,write) || memcmp(&h,&wire,sizeof(h))) return false;
  bytes+=28;
  for(uint32_t pos=0;pos<h.count;) {
    unsigned count=h.count-pos<128?h.count-pos:128;
    uint32_t words[128];
    if(write) memcpy(words,a+pos,count*4);
    if(!field_block(f,words,count,write,bytes)) return false;
    if(!write && memcmp(words,a+pos,count*4)) return false;
    pos+=count;
  }
  return true;
}
