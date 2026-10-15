#pragma once
// Test-only mathematical model: uint64 masked arithmetic, matrix row rotations.
// No production cipher/quarterround functions are called here.
#include <stdint.h>
#include <stddef.h>
namespace math_oracle {
static constexpr uint64_t mask=0xffffffffULL;
inline uint64_t rotate(uint64_t x,int n) {
  const uint64_t scale=uint64_t(1)<<n;
  return ((x*scale)&mask)+(x/(uint64_t(1)<<(32-n)));
}
inline void quarter(uint64_t& a,uint64_t& b,uint64_t& c,uint64_t& d) {
  a=(a+b)&mask;d=rotate(d^a,16);c=(c+d)&mask;b=rotate(b^c,12);
  a=(a+b)&mask;d=rotate(d^a,8);c=(c+d)&mask;b=rotate(b^c,7);
}
inline void inverse(uint64_t& a,uint64_t& b,uint64_t& c,uint64_t& d) {
  b=rotate(b,25)^c;c=(c-d)&mask;d=rotate(d,24)^a;a=(a-b)&mask;
  b=rotate(b,20)^c;c=(c-d)&mask;d=rotate(d,16)^a;a=(a-b)&mask;
}
inline void shift(uint64_t x[4][4],bool left) {
  for(int row=1;row<4;++row) {
    uint64_t temp[4];
    for(int col=0;col<4;++col) temp[col]=x[row][(col+(left?row:4-row))%4];
    for(int col=0;col<4;++col) x[row][col]=temp[col];
  }
}
inline void permute(uint64_t x[4][4],bool undo=false) {
  for(int round=0;round<10;++round) {
    if(!undo) {
      for(int col=0;col<4;++col) quarter(x[0][col],x[1][col],x[2][col],x[3][col]);
      shift(x,true);
      for(int col=0;col<4;++col) quarter(x[0][col],x[1][col],x[2][col],x[3][col]);
      shift(x,false);
    } else {
      shift(x,true);
      for(int col=0;col<4;++col) inverse(x[0][col],x[1][col],x[2][col],x[3][col]);
      shift(x,false);
      for(int col=0;col<4;++col) inverse(x[0][col],x[1][col],x[2][col],x[3][col]);
    }
  }
}
inline uint64_t word(const uint8_t* bytes) {
  uint64_t value=0;
  for(int i=3;i>=0;--i) value=value*256+bytes[i];
  return value;
}
inline void initial(const uint8_t* key,const uint8_t* nonce,uint64_t counter,uint64_t out[4][4]) {
  const uint8_t constant[]="expand 32-byte k";
  for(int col=0;col<4;++col) out[0][col]=word(constant+4*col);
  for(int col=0;col<8;++col) out[1+col/4][col%4]=word(key+4*col);
  out[3][0]=counter&mask;out[3][1]=counter>>32;
  out[3][2]=word(nonce);out[3][3]=word(nonce+4);
}
inline void block(const uint8_t* key,const uint8_t* nonce,uint64_t counter,uint8_t out[64]) {
  uint64_t original[4][4],mixed[4][4];initial(key,nonce,counter,original);
  for(int r=0;r<4;++r) for(int c=0;c<4;++c) mixed[r][c]=original[r][c];
  permute(mixed);
  for(int r=0;r<4;++r) for(int c=0;c<4;++c) {
    uint64_t value=(mixed[r][c]+original[r][c])&mask;
    for(int byte=0;byte<4;++byte) {out[(r*4+c)*4+byte]=value%256;value/=256;}
  }
}
inline void crypt(const uint8_t* key,const uint8_t* nonce,uint64_t counter,uint8_t* bytes,size_t size) {
  for(size_t start=0;start<size;start+=64) {
    uint8_t block_bytes[64];block(key,nonce,counter++,block_bytes);
    for(size_t i=0;i<64 && start+i<size;++i) bytes[start+i]^=block_bytes[i];
  }
}
}
