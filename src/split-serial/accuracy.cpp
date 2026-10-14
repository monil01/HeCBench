#define main benchmark_main
#include "main.cpp"
#undef main
#include <algorithm>
#include <vector>

int main()
{
  size_t checks=0;
  unsigned state=512;
  for(int blocks:{1,2,3,17}) for(int kind=0;kind<6;++kind) {
    int n=blocks*512;
    std::vector<unsigned> data(n),gold;
    for(int i=0;i<n;++i) {
      state=state*1664525u+1013904223u;
      unsigned low=kind==0?0:kind==1?15:kind==2?unsigned(i%16):kind==3?unsigned(15-i%16):state%16;
      // Tag high bits to prove stable ranks, not just sorted low bits.
      data[i]=(unsigned(i)<<4)|low;
    }
    gold=data;
    for(int b=0;b<n;b+=512)
      std::stable_sort(gold.begin()+b,gold.begin()+b+512,
                       [](unsigned a,unsigned b){return (a&15)<(b&15);});
    for(int repeat=0;repeat<5;++repeat) {
      split_blocks(data.data(),n);
      if(data!=gold) return 1;
      checks+=n;
    }
  }
  std::vector<unsigned> native(512),input(512);
  for(int i=0;i<512;++i) native[i]=input[i]=(511-i)%16;
  split_blocks(native.data(),512);
  if(!verify(native.data(),input.data(),128,512)) return 1;
  native[511]=16;
  if(verify(native.data(),input.data(),128,512)) return 1;
  printf("PASS: %zu independent stable-sort tagged-key outputs and native fault rejection\n",checks);
}
