#include <cmath>
#include <cstdio>
#include <cstdlib>
#include "validation.h"
#include "reference.h"
// This translation unit uses original -ffast-math, not the strict math oracle.
void original_inputs(int classes,int boxes,int directions,float* c,float* b,float* d) {
  srand(123);
  for(int i=0;i<classes;++i)c[i]=rand()/(float)RAND_MAX;
  for(int i=0;i<boxes;++i)b[i]=rand()/(float)RAND_MAX;
  for(int i=0;i<directions;++i)d[i]=rand()/(float)RAND_MAX;
}
int original_reference(const Geometry& g,const float* c,float* b,const float* d,
                       const float* anchors,const float* bottoms,float* out,float* scores) {
  return reference(c,b,d,anchors,bottoms,out,scores,g.minx,g.maxx,g.miny,g.maxy,
                   g.x*g.y,g.x,g.y,g.anchors,g.classes,g.values,g.threshold,g.offset);
}
