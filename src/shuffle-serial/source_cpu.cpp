#include "shuffle.h"
void matrixTransposeCPUReference(float *output,const float *input,unsigned numGroups,unsigned subGroupSize){
 for(unsigned i=0;i<numGroups;i++)for(unsigned j=0;j<subGroupSize;j++)
  output[i*subGroupSize+j]=input[i*subGroupSize+subGroupSize-j-1];
}
