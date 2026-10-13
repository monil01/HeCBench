#include "gemm.h"
#include <cstdlib>
int main() {
  Matrix p(2,3,128);const float a[]={1,-1,2,-2},b[]={.5f,.25f,-.5f,1};
  for(int i=0;i<2;++i)for(int k=0;k<128;++k)p.a[i*128+k]=encode_e4m3(a[k%4]);
  for(int j=0;j<3;++j)for(int k=0;k<128;++k)p.b[j*128+k]=encode_e4m3(b[k%4]);
  p.alpha=.5f;p.a_scale=.5f;p.b_scale=2;p.beta=.25f;
  for(int i=0;i<6;++i)p.c[i]=encode_bf16(float(i));
  gemm(p);
  for(int i=0;i<6;++i)if(decode_bf16(p.d[i])!=-44.f+.25f*i)return 1;
  // Mutate one row of each operand: cached duplicate assumptions must not persist.
  p.a[0]=encode_e4m3(2);p.b[0]=encode_e4m3(1);gemm(p);
  for(int j=0;j<3;++j)for(int i=0;i<2;++i) {
    float delta=i==0?(j==0?.75f:.25f):(j==0?.25f:0.f);
    if(decode_bf16(p.d[j*2+i])!=-44.f+.25f*(j*2+i)+delta)return 2;
  }
  std::puts("PASS signed nonunit identical rows/scales/beta epilogue, fresh mutation fallback:12 exact outputs");
}
