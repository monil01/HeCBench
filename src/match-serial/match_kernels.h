// Original MATCH dimensions and scalar four-component storage (not SIMD).
#ifndef MATCH_KERNELS_H
#define MATCH_KERNELS_H
#include <cstring>
#define NPTS (2048*8)
#define NDIM 128
#define M1W 128
#define M2W 16
#define M2H 16
#define M5W 16
#define M5H 16
#define M5R 4
#define M7W 32
#define M7H 32
#define M7R 4
#define NRX 2
#define NUM (NRX*M7R)
struct float4 { float x,y,z,w; };
inline float4 match_load4(const float *p, int index) {
  float4 value;
  std::memcpy(&value,p+4*index,sizeof(value));
  return value;
}
void Match1(const float*,const float*,float*,int*,int);
void Match2(const float*,const float*,float*,int*,int);
void Match3(const float*,const float*,float*,int*,int);
void Match4(const float*,const float*,float*,int*,int);
void Match5(const float*,const float*,float*,int*,int);
void Match6(const float*,const float*,float*,int*,int);
void Match7(const float*,const float*,float*,int*,int);
void Match8(const float*,const float*,float*,int*,int);
void Match9(const float*,const float*,float*,int*,int);
void Match10(const float*,const float*,float*,int*,int);
#endif
