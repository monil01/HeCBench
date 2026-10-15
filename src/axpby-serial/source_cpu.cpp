#include "axpby.h"
// Exact original driver's independent host reference arithmetic/order.
void axpby_source(const Tensor *tensors,int ntensors,float a,float b,float **gold){
  for(int n=0;n<ntensors;n++)for(int64_t i=0;i<tensors[n].length;i++)gold[n][i]=a*tensors[n].x[i]+b*tensors[n].y[i];
}
