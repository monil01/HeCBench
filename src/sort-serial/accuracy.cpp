#define main benchmark_main
#include "main.cpp"
#undef main
#include <algorithm>

int main()
{
  size_t checked=0;unsigned state=512;
  for(size_t n:{size_t(4),size_t(12),size_t(64),size_t(260),size_t(1024),size_t(4092),size_t(65536)}) for(int kind=0;kind<6;++kind) {
    std::vector<T> data(n),scratch(n),gold;T counts[16*64];
    for(size_t i=0;i<n;++i) {
      state=state*1664525u+1013904223u;
      data[i]=kind==0?0:kind==1?UINT_MAX:kind==2?T(i):kind==3?T(n-i):kind==4?T(i%16):state;
    }
    gold=data;std::sort(gold.begin(),gold.end());
    auto intermediate=data;
    for(unsigned shift=0;shift<32;shift+=4) {
      T *in=(shift/4)%2?scratch.data():data.data();
      T *out=(shift/4)%2?data.data():scratch.data();
      sort_reduce(in,n,shift,counts);sort_top_scan(counts);
      sort_bottom_scan(in,out,n,shift,counts);
      std::stable_sort(intermediate.begin(),intermediate.end(),[shift](T a,T b){return ((a>>shift)&15)<((b>>shift)&15);});
      for(size_t i=0;i<n;++i) if(out[i]!=intermediate[i]) return 1;
      checked+=n;
    }
    if(data!=gold) return 1;
    for(int repeat=0;repeat<3;++repeat) {
      radix_sort(data.data(),scratch.data(),n,counts);
      if(data!=gold) return 1;
      checked+=n;
    }
  }
  printf("PASS: %zu independent stable-digit/full32-bit/permutation/tail/repeated outputs\n",checked);
}
