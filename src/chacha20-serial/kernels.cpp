#include "kernels.h"
void hex_to_raw(const char* src,int n,uint8_t* dst,const uint8_t* table,int lane,int lanes) {
  for(int i=lane;i<n/2;i+=lanes) {
    uint8_t hi=table[static_cast<unsigned char>(src[i*2])];
    uint8_t lo=table[static_cast<unsigned char>(src[i*2+1])];
    dst[i]=(hi<<4)|lo;
  }
}
void test_keystreams(const char* key,const char* nonce,const char* stream,const uint8_t* table,
                    uint8_t* raw_key,uint8_t* raw_nonce,uint8_t* raw_stream,uint8_t* result,
                    int key_size,int nonce_size,int stream_size,KernelState* capture) {
  // Exactly one source team, all256 strided lanes, including inactive lanes.
  for(int team=0;team<1;++team) {
    for(int lane=0;lane<256;++lane) {
      hex_to_raw(key,key_size,raw_key,table,lane,256);
      hex_to_raw(nonce,nonce_size,raw_nonce,table,lane,256);
      hex_to_raw(stream,stream_size,raw_stream,table,lane,256);
    }
    // Source omitted the dependency barrier: complete all decode writes first.
    for(int lane=0;lane<256;++lane) if(lane==0) {
      Chacha20 chacha(raw_key,raw_nonce);
      chacha.crypt(result,stream_size/2);
      if(capture) {
        for(int i=0;i<16;++i) capture->words[i]=chacha.block.state[i];
        for(int i=0;i<64;++i) capture->keystream[i]=chacha.keystream8[i];
        capture->position=chacha.position;
      }
    }
  }
}
