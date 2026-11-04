#pragma once
#include <cstdint>
#include <cstring>
#include <cmath>
#include <stdexcept>
// Logical row-major packed A(M,K), B(N,K); one byte scale per16K.
// CPU matrix representation, without a GPU scale-swizzle ABI claim.
struct BFloat16 {
    uint16_t bits;
    static BFloat16 fromFloat(float x) {
        uint32_t u;std::memcpy(&u,&x,4);
        if((u&0x7fffffffU)>0x7f800000U)return {uint16_t((u>>16)|0x40U)};
        u+=0x7fffU+((u>>16)&1U);return {uint16_t(u>>16)};
    }
    float value() const {uint32_t u=uint32_t(bits)<<16;float x;std::memcpy(&x,&u,4);return x;}
};
static_assert(sizeof(BFloat16)==2,"Primary BF16 output storage");
static float fp4Value(uint8_t nibble) {
    static const float magnitudes[8]={0.f,.5f,1.f,1.5f,2.f,3.f,4.f,6.f};
    return nibble&8 ? -magnitudes[nibble&7] : magnitudes[nibble&7];
}
static float scaleValue(uint8_t byte) {
    unsigned exponent=(byte>>3)&15,mantissa=byte&7;
    return exponent ? std::ldexp(float(8+mantissa),int(exponent)-10)
                    : std::ldexp(float(mantissa),-9);
}
// Every destination traverses every packed operand on every call.
__attribute__((noinline)) void fp4Matmul(int m,int n,int k,const uint8_t* a,
    const uint8_t* b,const uint8_t* as,const uint8_t* bs,BFloat16* d) {
    if(m<=0||n<=0||k<=0||k%16)throw std::invalid_argument("Invalid FP4 dimensions");
    for(int col=0;col<n;++col)for(int row=0;row<m;++row) {
        float sum=0.f;
        for(int block=0;block<k/16;++block) {
            const float sa=scaleValue(as[size_t(row)*(k/16)+block]);
            const float sb=scaleValue(bs[size_t(col)*(k/16)+block]);
            for(int pair=0;pair<8;++pair) {
                const uint8_t av=a[size_t(row)*(k/2)+block*8+pair];
                const uint8_t bv=b[size_t(col)*(k/2)+block*8+pair];
                const float al=fp4Value(av&15)*sa,bl=fp4Value(bv&15)*sb;
                const float ah=fp4Value(av>>4)*sa,bh=fp4Value(bv>>4)*sb;
                sum+=al*bl;sum+=ah*bh;
            }
        }
        // Original alpha=1, beta=0: no read of an uninitialized C matrix.
        d[size_t(col)*m+row]=BFloat16::fromFloat(sum);
    }
}
