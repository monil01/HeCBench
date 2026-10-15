#include "distance.h"
void distance_device(const double4 *loc,double *dist,int n,int iteration) {
  auto start=std::chrono::steady_clock::now();
  for(int i=0;i<iteration;++i) distance_once(loc,dist,n);
  auto end=std::chrono::steady_clock::now();
  auto time=std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
  printf("Average kernel execution time %f (s)\n",(time*1e-9f)/iteration);
}
