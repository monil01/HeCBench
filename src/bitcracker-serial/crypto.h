// SPDX-License-Identifier: GPL-2.0-only
// Scalar reference of the SHA-256 / AES-256 operations in BitCracker.
#pragma once
#include <cstdint>
#include <cstring>
#include <vector>
#include <string>
#include <stdexcept>

static const uint32_t iv[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,
    0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
static const uint32_t constants[64] = {
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
static uint32_t rotr(uint32_t x, unsigned n) { return (x >> n) | (x << (32-n)); }
static uint32_t bigword(const uint8_t* p) {
    return uint32_t(p[0])<<24 | uint32_t(p[1])<<16 | uint32_t(p[2])<<8 | p[3];
}
static void putword(uint8_t* p, uint32_t x) {
    for (int i=0; i<4; ++i) p[i]=uint8_t(x>>(24-8*i));
}
static void expand(uint32_t* w) {
    for (int i=16; i<64; ++i) {
        uint32_t x=w[i-15], y=w[i-2];
        w[i]=w[i-16]+w[i-7]+(rotr(x,7)^rotr(x,18)^(x>>3))
             +(rotr(y,17)^rotr(y,19)^(y>>10));
    }
}
static void compress(uint32_t* state, const uint32_t* w) {
    uint32_t a=state[0],b=state[1],c=state[2],d=state[3],
             e=state[4],f=state[5],g=state[6],h=state[7];
    for (int i=0; i<64; ++i) {
        uint32_t t=h+(rotr(e,6)^rotr(e,11)^rotr(e,25))+((e&f)^(~e&g))+constants[i]+w[i];
        uint32_t u=(rotr(a,2)^rotr(a,13)^rotr(a,22))+((a&b)^(a&c)^(b&c));
        h=g; g=f; f=e; e=d+t; d=c; c=b; b=a; a=t+u;
    }
    state[0]+=a; state[1]+=b; state[2]+=c; state[3]+=d;
    state[4]+=e; state[5]+=f; state[6]+=g; state[7]+=h;
}
static void sha256(const std::vector<uint8_t>& input, uint8_t* digest) {
    std::vector<uint8_t> data=input;
    uint64_t bits=uint64_t(data.size())*8;
    data.push_back(0x80);
    while (data.size()%64!=56) data.push_back(0);
    for (int i=7; i>=0; --i) data.push_back(uint8_t(bits>>(8*i)));
    uint32_t state[8]; std::memcpy(state,iv,sizeof(iv));
    for (size_t offset=0; offset<data.size(); offset+=64) {
        uint32_t w[64];
        for (int i=0; i<16; ++i) w[i]=bigword(data.data()+offset+4*i);
        expand(w); compress(state,w);
    }
    for (int i=0; i<8; ++i) putword(digest+4*i,state[i]);
}
static void schedules(const uint8_t* salt, std::vector<uint32_t>& result) {
    // All 1,048,576 second-block schedules, including LE uint64 counter,
    // 0x80 padding and BE length 88*8, exactly as kernel_w_block.
    for (uint64_t counter=0; counter<1048576; ++counter) {
        uint8_t block[64]={};
        std::memcpy(block,salt,16);
        for (int j=0; j<8; ++j) block[16+j]=uint8_t(counter>>(8*j));
        block[24]=0x80; block[62]=2; block[63]=0xc0;
        uint32_t* w=result.data()+counter*64;
        for (int j=0; j<16; ++j) w[j]=bigword(block+4*j);
        expand(w);
    }
}
static void derive(const std::string& password, const std::vector<uint32_t>& pre, uint8_t* key) {
    // Source widens each dictionary byte with a zero byte (UTF-16LE for ASCII).
    std::vector<uint8_t> utf;
    for (unsigned char c: password) { utf.push_back(c); utf.push_back(0); }
    uint8_t first[32], second[32]; sha256(utf,first);
    sha256(std::vector<uint8_t>(first,first+32),second);
    uint32_t previous[8]={}, initial[8];
    for (int j=0; j<8; ++j) initial[j]=bigword(second+4*j);
    for (size_t counter=0; counter<1048576; ++counter) {
        uint32_t w[64], state[8];
        std::memcpy(w,previous,32); std::memcpy(w+8,initial,32);
        expand(w); std::memcpy(state,iv,sizeof(iv)); compress(state,w);
        compress(state,pre.data()+counter*64);
        std::memcpy(previous,state,32);
    }
    for (int j=0; j<8; ++j) putword(key+4*j,previous[j]);
}
static uint8_t multiply(uint8_t a, uint8_t b) {
    uint8_t result=0;
    for (int i=0; i<8; ++i) {
        if (b&1) result^=a;
        a=uint8_t((a<<1)^((a&0x80)?0x1b:0)); b>>=1;
    }
    return result;
}
struct AES {
    uint8_t box[256], roundkey[240];
    explicit AES(const uint8_t* key) {
        for (int i=0; i<256; ++i) {
            uint8_t x=1, a=uint8_t(i); unsigned power=254;
            while (power) { if (power&1) x=multiply(x,a); a=multiply(a,a); power>>=1; }
            uint8_t s=x;
            for (int shift=1; shift<=4; ++shift) s^=uint8_t((x<<shift)|(x>>(8-shift)));
            box[i]=s^0x63;
        }
        std::memcpy(roundkey,key,32); uint8_t rc=1;
        for (int n=32; n<240; n+=4) {
            uint8_t t[4]; std::memcpy(t,roundkey+n-4,4);
            if (n%32==0) {
                uint8_t v=t[0]; t[0]=box[t[1]]^rc; t[1]=box[t[2]];
                t[2]=box[t[3]]; t[3]=box[v]; rc=multiply(rc,2);
            } else if (n%32==16) for (int j=0; j<4; ++j) t[j]=box[t[j]];
            for (int j=0; j<4; ++j) roundkey[n+j]=roundkey[n-32+j]^t[j];
        }
    }
    void encrypt(const uint8_t* input, uint8_t* output) const {
        uint8_t state[16];
        for (int j=0; j<16; ++j) state[j]=input[j]^roundkey[j];
        for (int round=1; round<=14; ++round) {
            uint8_t shifted[16];
            for (int c=0; c<4; ++c) for (int r=0; r<4; ++r)
                shifted[4*c+r]=box[state[4*((c+r)%4)+r]];
            std::memcpy(state,shifted,16);
            if (round<14) for (int c=0; c<4; ++c) {
                uint8_t* p=state+4*c; uint8_t a=p[0],b=p[1],d=p[2],e=p[3];
                p[0]=multiply(a,2)^multiply(b,3)^d^e;
                p[1]=a^multiply(b,2)^multiply(d,3)^e;
                p[2]=a^b^multiply(d,2)^multiply(e,3);
                p[3]=multiply(a,3)^b^d^multiply(e,2);
            }
            for (int j=0; j<16; ++j) state[j]^=roundkey[round*16+j];
        }
        std::memcpy(output,state,16);
    }
};
static bool authenticate(const uint8_t* key,const uint8_t* nonce,const uint8_t* vmk,
                         const uint8_t* mac,uint8_t* plaintext,uint8_t* tag) {
    AES aes(key); uint8_t ctr[16]={2},stream[16],chain[16],block[16];
    std::memcpy(ctr+1,nonce,12);
    for (int offset=0; offset<44; offset+=16) {
        ctr[15]=uint8_t(1+offset/16); aes.encrypt(ctr,stream);
        for (int j=0; j<16 && offset+j<44; ++j) plaintext[offset+j]=vmk[offset+j]^stream[j];
    }
    uint8_t b0[16]={0x3a}; std::memcpy(b0+1,nonce,12); b0[15]=44;
    aes.encrypt(b0,chain);
    for (int offset=0; offset<44; offset+=16) {
        for (int j=0; j<16; ++j) block[j]=chain[j]^((offset+j<44)?plaintext[offset+j]:0);
        aes.encrypt(block,chain);
    }
    ctr[15]=0; aes.encrypt(ctr,stream); bool equal=true;
    for (int j=0; j<16; ++j) { tag[j]=chain[j]^stream[j]; equal &= tag[j]==mac[j]; }
    return equal;
}
static std::string hex(const uint8_t* data,size_t size) {
    const char digits[]="0123456789abcdef"; std::string s;
    for (size_t i=0; i<size; ++i) { s+=digits[data[i]>>4]; s+=digits[data[i]&15]; }
    return s;
}
static std::vector<uint8_t> unhex(const std::string& s,size_t size) {
    if (s.size()!=2*size) throw std::runtime_error("Wrong hex length");
    std::vector<uint8_t> bytes(size);
    for (size_t i=0; i<s.size(); ++i) {
        char c=s[i]; int v=c>='0'&&c<='9'?c-'0':c>='a'&&c<='f'?c-'a'+10:c>='A'&&c<='F'?c-'A'+10:-1;
        if (v<0) throw std::runtime_error("Invalid hex digit");
        bytes[i/2]=uint8_t((bytes[i/2]<<4)|v);
    }
    return bytes;
}

// Independent candidates use ordinary uint32 loops over eight local states.
// Every chain retains both SHA blocks/all rounds for all 1048576 counters.
static void derive_group8(const std::string* passwords,const uint32_t* pre,
                   uint8_t keys[8][32]) {
  uint32_t previous[8][8]={},initial[8][8];
  for(int lane=0;lane<8;++lane) {
    std::vector<uint8_t> utf;
    for(unsigned char c:passwords[lane]) { utf.push_back(c); utf.push_back(0); }
    uint8_t first[32],second[32];
    sha256(utf,first); sha256(std::vector<uint8_t>(first,first+32),second);
    for(int k=0;k<8;++k) initial[k][lane]=bigword(second+4*k);
  }
  for(size_t counter=0;counter<1048576;++counter) {
    uint32_t w[64][8],state[8][8];
    for(int k=0;k<8;++k) for(int lane=0;lane<8;++lane) {
      w[k][lane]=previous[k][lane];w[k+8][lane]=initial[k][lane];
      state[k][lane]=iv[k];
    }
    for(int k=16;k<64;++k) for(int lane=0;lane<8;++lane) {
      uint32_t x=w[k-15][lane],y=w[k-2][lane];
      w[k][lane]=w[k-16][lane]+w[k-7][lane]+(rotr(x,7)^rotr(x,18)^(x>>3))
            +(rotr(y,17)^rotr(y,19)^(y>>10));
    }
    // Each block executes all 64 rounds across every candidate lane.
    // Only the second block's actual salt/counter schedule is shared.
    for(int block=0;block<2;++block) {
      uint32_t a[8],b[8],c[8],d[8],e[8],f[8],g[8],h[8];
      for(int lane=0;lane<8;++lane) {
        a[lane]=state[0][lane];b[lane]=state[1][lane];c[lane]=state[2][lane];d[lane]=state[3][lane];
        e[lane]=state[4][lane];f[lane]=state[5][lane];g[lane]=state[6][lane];h[lane]=state[7][lane];
      }
      for(int round=0;round<64;++round) {
        const uint32_t shared=pre[counter*64+round];
        for(int lane=0;lane<8;++lane) {
          uint32_t word=block==0?w[round][lane]:shared;
          uint32_t t=h[lane]+(rotr(e[lane],6)^rotr(e[lane],11)^rotr(e[lane],25))
              +((e[lane]&f[lane])^(~e[lane]&g[lane]))+constants[round]+word;
          uint32_t u=(rotr(a[lane],2)^rotr(a[lane],13)^rotr(a[lane],22))
              +((a[lane]&b[lane])^(a[lane]&c[lane])^(b[lane]&c[lane]));
          h[lane]=g[lane];g[lane]=f[lane];f[lane]=e[lane];e[lane]=d[lane]+t;
          d[lane]=c[lane];c[lane]=b[lane];b[lane]=a[lane];a[lane]=t+u;
        }
      }
      for(int lane=0;lane<8;++lane) {
        state[0][lane]+=a[lane];state[1][lane]+=b[lane];state[2][lane]+=c[lane];state[3][lane]+=d[lane];
        state[4][lane]+=e[lane];state[5][lane]+=f[lane];state[6][lane]+=g[lane];state[7][lane]+=h[lane];
      }
    }
    for(int k=0;k<8;++k) for(int lane=0;lane<8;++lane) previous[k][lane]=state[k][lane];
  }
  for(int lane=0;lane<8;++lane) for(int k=0;k<8;++k) putword(keys[lane]+4*k,previous[k][lane]);
}
