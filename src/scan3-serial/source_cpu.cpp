// Test only. Actual read-only included source helper, plus literal CUDA CPU
// verification body. Neither is called by production scan.cpp.
#include <ctime>
#include <iostream>
#include <vector>
#include <cmath>
#include <cstdlib>
#include <cstring>
namespace original {
#include "../scan2-cuda/scan.h"
}
void source_fill(float* input,int n){original::fillRandom<float>(input,n,1,0,255);}
bool source_compare(const float* a,const float* b,int n){return original::compare<float>(a,b,n,0.001f);}
void source_reference(float* output,const float* input,unsigned length){
  output[0]=0;
  for(unsigned int i=1;i<length;++i){output[i]=input[i-1]+output[i-1];}
}
