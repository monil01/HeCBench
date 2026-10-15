#pragma once
// Original OMP cipher compiled UNMODIFIED except symbol names, pragmas ignored
// in host-only test compilation. This is source comparison, NOT math oracle.
#define Chacha20Block SourceBlock
#define Chacha20 SourceCipher
#include "../chacha20-omp/chacha20.h"
#undef Chacha20
#undef Chacha20Block

inline void source_launch(const char* key,const char* nonce,const char* stream,const uint8_t* table,
                          uint8_t* raw_key,uint8_t* raw_nonce,uint8_t* raw_stream,uint8_t* result,
                          int key_size,int nonce_size,int stream_size,KernelState& capture) {
  for(int lane=0;lane<256;++lane) {
    for(int i=lane;i<key_size/2;i+=256) raw_key[i]=(table[static_cast<unsigned char>(key[i*2])]<<4)|table[static_cast<unsigned char>(key[i*2+1])];
    for(int i=lane;i<nonce_size/2;i+=256) raw_nonce[i]=(table[static_cast<unsigned char>(nonce[i*2])]<<4)|table[static_cast<unsigned char>(nonce[i*2+1])];
    for(int i=lane;i<stream_size/2;i+=256) raw_stream[i]=(table[static_cast<unsigned char>(stream[i*2])]<<4)|table[static_cast<unsigned char>(stream[i*2+1])];
  }
  SourceCipher cipher(raw_key,raw_nonce);cipher.crypt(result,stream_size/2);
  for(int i=0;i<16;++i) capture.words[i]=cipher.block.state[i];
  for(int i=0;i<64;++i) capture.keystream[i]=cipher.keystream8[i];
  capture.position=cipher.position;
}
