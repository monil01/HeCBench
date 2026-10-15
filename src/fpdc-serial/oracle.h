#ifndef FPDC_ORACLE_H
#define FPDC_ORACLE_H
#include "kernels.h"
#include <vector>
#include <cstdint>
#include <cstring>
// Validation only: independent sequential packet-format encoder/decoder.
// No production clz, prefix scan or kernel calls.
static std::vector<unsigned char> reference_packet(const ull *words,int count,int dim) {
  std::vector<unsigned char> result;
  ull history[32]={};
  for(int begin=0;begin<count;begin+=32) {
    unsigned char codes[16]={};
    std::vector<unsigned char> payload;
    for(int lane=0;lane<32;++lane) {
      ull difference=words[begin+lane]-history[lane];
      unsigned sign=(difference&(1ULL<<63))?8:0;
      ull magnitude=sign?(~difference+1):difference;
      unsigned bytes=0;for(ull v=magnitude;v;v>>=8)++bytes;
      if(bytes==2)bytes=3;
      unsigned compact=bytes>=3?bytes-1:bytes;
      codes[lane/2]|=(unsigned char)((sign|compact)<<(4*(lane%2)));
      for(unsigned b=0;b<bytes;++b)payload.push_back((unsigned char)(magnitude>>(8*b)));
    }
    result.insert(result.end(),codes,codes+16);
    result.insert(result.end(),payload.begin(),payload.end());
    for(int lane=0;lane<32;++lane)history[lane]=words[begin+32-dim+lane%dim];
  }
  return result;
}
static bool decode_packet(const unsigned char *input,size_t size,int count,int dim,
                          std::vector<ull> &decoded) {
  decoded.assign(count,0);
  size_t position=0;ull history[32]={};
  for(int begin=0;begin<count;begin+=32) {
    if(size-position<16)return false;
    const unsigned char *codes=input+position;position+=16;
    for(int lane=0;lane<32;++lane) {
      unsigned code=(codes[lane/2]>>(4*(lane%2)))&15;
      unsigned bytes=code&7;if(bytes>=2)++bytes;
      if(bytes>size-position)return false;
      ull magnitude=0;
      for(unsigned b=0;b<bytes;++b)magnitude|=(ull)input[position++]<<(8*b);
      ull difference=(code&8)?0ULL-magnitude:magnitude;
      decoded[begin+lane]=history[lane]+difference;
    }
    for(int lane=0;lane<32;++lane)history[lane]=decoded[begin+32-dim+lane%dim];
  }
  return position==size;
}
#endif
