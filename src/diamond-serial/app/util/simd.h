// Ordinary byte arrays preserve the original 16-score batch layout.
// All operations are scalar C++ loops, without SIMD intrinsics.
#ifndef DIAMOND_SCALAR_BYTES_H
#define DIAMOND_SCALAR_BYTES_H
#include <cstdint>
#include <cstring>
#include <algorithm>
#define DIAMOND_SCALAR_BYTES
#define DIAMOND_SCALAR_TEST
struct Scalar_bytes { uint8_t lane[16]; };
static_assert(sizeof(Scalar_bytes) == 16, "score batch layout");
inline Scalar_bytes bytes_setzero_si128() { return Scalar_bytes{}; }
inline Scalar_bytes bytes_set1_epi8(int x) {
    Scalar_bytes r; for (int i=0;i<16;++i) r.lane[i]=uint8_t(x); return r;
}
inline Scalar_bytes bytes_set_epi32(int d, int c, int b, int a) {
    Scalar_bytes r; const uint32_t x[4]={uint32_t(a),uint32_t(b),uint32_t(c),uint32_t(d)};
    for(int i=0;i<4;++i) for(int j=0;j<4;++j) r.lane[4*i+j]=uint8_t(x[i]>>(8*j));
    return r;
}
inline Scalar_bytes bytes_set1_epi32(int x) { return bytes_set_epi32(x,x,x,x); }
inline Scalar_bytes bytes_set_epi8(int p,int o,int n,int m,int l,int k,int j,int i,
                                   int h,int g,int f,int e,int d,int c,int b,int a) {
    return Scalar_bytes{{uint8_t(a),uint8_t(b),uint8_t(c),uint8_t(d),uint8_t(e),uint8_t(f),
        uint8_t(g),uint8_t(h),uint8_t(i),uint8_t(j),uint8_t(k),uint8_t(l),uint8_t(m),uint8_t(n),uint8_t(o),uint8_t(p)}};
}
inline Scalar_bytes bytes_loadu_si128(const Scalar_bytes* p) { Scalar_bytes r; std::memcpy(&r,p,16); return r; }
inline Scalar_bytes bytes_load_si128(const Scalar_bytes* p) { return bytes_loadu_si128(p); }
inline void bytes_storeu_si128(Scalar_bytes* p, Scalar_bytes x) { std::memcpy(p,&x,16); }
inline Scalar_bytes bytes_adds_epu8(Scalar_bytes a, Scalar_bytes b) {
    for(int i=0;i<16;++i) { a.lane[i]=uint8_t(std::min(255,int(a.lane[i])+int(b.lane[i]))); } return a;
}
inline Scalar_bytes bytes_subs_epu8(Scalar_bytes a, Scalar_bytes b) {
    for(int i=0;i<16;++i) { a.lane[i]=uint8_t(std::max(0,int(a.lane[i])-int(b.lane[i]))); } return a;
}
inline Scalar_bytes bytes_max_epu8(Scalar_bytes a, Scalar_bytes b) {
    for(int i=0;i<16;++i) { a.lane[i]=std::max(a.lane[i],b.lane[i]); } return a;
}
inline Scalar_bytes bytes_min_epu8(Scalar_bytes a, Scalar_bytes b) {
    for(int i=0;i<16;++i) { a.lane[i]=std::min(a.lane[i],b.lane[i]); } return a;
}
inline Scalar_bytes bytes_cmpeq_epi8(Scalar_bytes a, Scalar_bytes b) {
    for(int i=0;i<16;++i) { a.lane[i]=a.lane[i]==b.lane[i]?255:0; } return a;
}
inline Scalar_bytes bytes_cmpgt_epi8(Scalar_bytes a, Scalar_bytes b) {
    for(int i=0;i<16;++i) { a.lane[i]=int8_t(a.lane[i])>int8_t(b.lane[i])?255:0; } return a;
}
inline Scalar_bytes bytes_and_si128(Scalar_bytes a, Scalar_bytes b) {
    for(int i=0;i<16;++i) { a.lane[i]&=b.lane[i]; } return a;
}
inline Scalar_bytes bytes_or_si128(Scalar_bytes a, Scalar_bytes b) {
    for(int i=0;i<16;++i) { a.lane[i]|=b.lane[i]; } return a;
}
inline Scalar_bytes bytes_xor_si128(Scalar_bytes a, Scalar_bytes b) {
    for(int i=0;i<16;++i) { a.lane[i]^=b.lane[i]; } return a;
}
inline unsigned bytes_movemask_epi8(Scalar_bytes a) {
    unsigned r=0; for(int i=0;i<16;++i) r|=unsigned(a.lane[i]>>7)<<i; return r;
}
inline bool bytes_testz_si128(Scalar_bytes a, Scalar_bytes b) {
    for(int i=0;i<16;++i) { if(a.lane[i]&b.lane[i]) return false; } return true;
}
#endif
