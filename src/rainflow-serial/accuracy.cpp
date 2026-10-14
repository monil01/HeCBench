#define main benchmark_main
#include "main.cpp"
#undef main

int main()
{
  size_t fields=0;
  for(int n:{2,3,4,7,16,99,100,255,512,1000}) for(int pattern=0;pattern<9;++pattern) {
    std::vector<double> history(n),extrema(n+1);
    std::vector<int> indices(n+1);
    std::vector<double3> actual(n+1);
    unsigned state=123;
    for(int i=0;i<n;++i) {
      state=state*1664525u+1013904223u;
      history[i]=pattern==0?0:pattern==1?i:pattern==2?-i:pattern==3?i%2:
        pattern==4?(i/3)%2:pattern==5?double(int(i%7)-3):
        pattern==6?double(state)/4294967295.0:pattern==7?double(int(state%17)-8)*1e12:double(int(state%17)-8)*1e-12;
    }
    auto expected=independent_cycles(history.data(),n);
    int count=0;
    Execute(history.data(),n,extrema.data(),indices.data(),actual.data(),&count);
    if(!cycle_equal(actual.data(),count,expected)) { printf("FAIL length%d pattern%d\n",n,pattern);return 1; }
    long double weighted=0,variation=0;
    for(const auto &c:expected) weighted+=(long double)c.x*c.y;
    for(int i=1;i<n;++i) variation+=fabsl((long double)history[i]-history[i-1])/2;
    if(fabsl(weighted-variation)>1e-12L*fmaxl(1,variation)) return 1;
    fields+=count*3;
    if(count) { actual[count-1].z+=1; if(cycle_equal(actual.data(),count,expected)) return 1; }
  }
  double triangle[3]={0,1,0},extrema[4]; int indices[4],count; double3 result[4];
  Execute(triangle,3,extrema,indices,result,&count);
  if(count!=2) return 1;
  for(int i=0;i<2;++i) if(result[i].x!=.5 || result[i].y!=1 || result[i].z!=.5) return 1;
  printf("PASS: %zu independent cycle count/range/mean fields, hand-derived triangle/plateaus and total-variation conservation\n",fields);
}
