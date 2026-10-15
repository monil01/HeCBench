#include "pool.h"
#include "process.h"
#include "reference.h"
// Unchanged original CPU reference, isolated from production translation unit.
void pool_source(const float *input,const float *output,const float *dy,float *dx,const Shape &s,bool channel_last,bool exclusive) {
  reference<AvgPoolGrad<float>,float>(input_count(s),input,output,dy,s.channels,s.ih,s.iw,s.oh,s.ow,11,11,4,4,1,1,AvgPoolGrad<float>{},exclusive,dx,channel_last);
}
