#define main benchmark_main
#include "main.cpp"
#undef main
#include <cassert>

int main() {
  const float tied[] = {3,3,3,2, 0,-1,0,0, 4,1,3,2, -2,-2,-3,-1};
  const int labels[] = {1,3,2,0};
  const int known[] = {0,0,3,4,4,4};
  for (int k = 0; k <= 5; ++k) {
    assert(selected_labels(4,4,k,tied,labels) == known[k]);
    assert(reference(4,4,k,tied,labels) == known[k]);
  }
  for (int k : {0,1,3,7,11}) {
    char a0[]="accuracy",a1[]="12",a2[]="7",a4[]="2";
    char a3[16]; snprintf(a3,sizeof a3,"%d",k);
    char* args[]={a0,a1,a2,a3,a4};
    if (benchmark_main(5,args)) return 1;
  }
  puts("PASS independent selection/tie/negative/rank-boundary checks");
}
