#define main benchmark_main
#include "main.cpp"
#undef main

int main() {
  const float data[]={-1.f,0.f,.25f,.5f,.75f,1.f,2.f};
  int actual[4]={},expected[4]={};
  for (int repeat=0;repeat<3;++repeat)
    bincount<int,float,int>(actual,data,4,0.f,1.f,7);
  const int known[]={3,3,3,6};
  reference<int,float,int>(expected,data,4,0.f,1.f,7,4,3);
  for (int i=0;i<4;++i)
    if (actual[i]!=known[i] || expected[i]!=known[i]) return 1;
  float uniform[33]; int counts[8]={};
  for (int i=0;i<33;++i) uniform[i]=i/32.f;
  bincount<int,float,int>(counts,uniform,8,0.f,1.f,33);
  for (int i=0;i<8;++i) if (counts[i]!=(i==7 ? 5 : 4)) return 1;
  puts("PASS independent signed/out-of-range/boundary/upper-inclusive/repeated/closed-form bin counts");
  return 0;
}
