#define main mxfp6_cli_main
#include "main.cpp"
#undef main
int main() {
  Matrices p(2,3,128,.5f,.25f);std::vector<uint8_t>ca(128),cb(128),packed;
  const uint8_t aa[]={8,40,16,48},bb[]={4,2,36,8};
  for(int k=0;k<128;++k){ca[k]=aa[k%4];cb[k]=bb[k%4];}
  pack_codes(ca,packed);for(int i=0;i<2;++i)std::copy(packed.begin(),packed.end(),p.a.begin()+i*96);
  pack_codes(cb,packed);for(int j=0;j<3;++j)std::copy(packed.begin(),packed.end(),p.b.begin()+j*96);
  for(int i=0;i<6;++i)p.d[i]=to_bf16(float(2*i));matmul(p);
  for(int i=0;i<6;++i)if(from_bf16(p.d[i])!=-44.f+.5f*i)return 1;
  // A row-scale mutation must leave the identical-row branch immediately.
  p.ascale[0]=128;p.beta=0;matmul(p);
  for(int j=0;j<3;++j)for(int i=0;i<2;++i)
    if(from_bf16(p.d[j*2+i])!=(i==0?-55.f:-44.f))return 2;
  std::puts("PASS signed/subnormal identical codes/scales/beta epilogue and scale-mutation fallback:12 exact outputs");
}
