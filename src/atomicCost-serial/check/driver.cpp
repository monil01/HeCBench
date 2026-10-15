// Test-only small caller of the unmodified full-length production driver logic.
// Default main always uses922521600; no environment/conditional work reduction.
#define main atomic_cost_original_main
#include "../main.cpp"
#undef main
int main(int argc,char**argv) {
  if(argc!=4) return 1;
  int length=std::atoi(argv[1]),size=std::atoi(argv[2]),repeat=std::atoi(argv[3]);
  return atomicCost<double>(length,size,repeat,1) &&
         atomicCost<int>(length,size,repeat,2) &&
         atomicCost<float>(length,size,repeat,3) ? 0:1;
}
