// Explicitly separate smaller-shape smoke executable; main CLI remains intact.
#define main standard_benchmark_main
#include "main.cpp"
#undef main
int main()
{
  std::printf("Bounded smoke only: M=16 N=24 repeat=3; standard workload is unchanged\n");
  bool ok = true;
  for (int k : {128,256,512,1024,2048}) ok = run_case(3,16,24,k) && ok;
  return ok ? 0 : 1;
}
