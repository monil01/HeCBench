#pragma once
// Test-only interfaces; never used by production kernel/driver.
struct Geometry {
  int x,y,anchors,classes,values;
  float minx,maxx,miny,maxy,threshold,offset;
};
struct MathRecord {double value[9],score,probabilities[3];int cls;bool accepted;};
void original_inputs(int classes,int boxes,int directions,float* c,float* b,float* d);
int original_reference(const Geometry& g,const float* c,float* b,const float* d,
                       const float* anchors,const float* bottoms,float* out,float* scores);
void independent_record(const Geometry& g,int location,int anchor,const float* c,
                        const float* b,const float* d,const float* anchors,
                        const float* bottoms,MathRecord& result);
