#include <cmath>
#include "validation.h"
// Independent strict wide mathematical model, never production functions.
static long double sigmoid(long double value) {
  const long double small=std::exp(-std::fabs(value));
  return value>=0 ? 1/(1+small):small/(1+small);
}
void independent_record(const Geometry& g,int location,int anchor,const float* c,
                        const float* b,const float* d,const float* anchors,
                        const float* bottoms,MathRecord& result) {
  const int index=location*g.anchors+anchor;
  result.cls=0;result.score=-1;
  for(int q=0;q<g.classes;++q) {
    result.probabilities[q]=double(sigmoid(c[index*g.classes+q]));
    if(result.probabilities[q]>result.score){result.score=result.probabilities[q];result.cls=q;}
  }
  result.accepted=result.score>=g.threshold;
  const float* residual=b+index*g.values;
  const float* a=anchors+anchor*4;
  const long double horizontal=std::hypot((long double)a[0],(long double)a[1]);
  const long double center[3]={
    ((long double)g.minx*(g.x-1-location%g.x)+(long double)g.maxx*(location%g.x))/(g.x-1),
    ((long double)g.miny*(g.y-1-location/g.x)+(long double)g.maxy*(location/g.x))/(g.y-1),
    (long double)a[2]/2+bottoms[anchor/2]};
  for(int axis=0;axis<3;++axis) {
    result.value[axis]=double(center[axis]+residual[axis]*(axis==2?(long double)a[2]:horizontal));
    result.value[axis+3]=double(std::exp((long double)residual[axis+3])*a[axis]);
  }
  // The in-place source angle ADD and subsequent SUBTRACT are FP32 stages.
  // Model those explicit quantizations, then wide modulo rather than copying
  // the production floor expression. This does not change production precision.
  const float angle=float(double(residual[6])+double(a[3]));
  const float phase=float(double(angle)-double(g.offset));
  const float period=float(std::acos(-1.L));
  const float quotient=float(double(phase)/double(period));
  const long double cycles=std::floor((long double)quotient);
  const long double remainder=(long double)phase-cycles*period;
  const int direction=d[2*index]>d[2*index+1]?0:1;
  result.value[6]=double(remainder+g.offset+period*direction);
  result.value[7]=result.cls;result.value[8]=index*g.values;
}
