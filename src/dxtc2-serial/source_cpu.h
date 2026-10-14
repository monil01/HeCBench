// Diagnostic reference only: actual unmodified OMP source scalar bodies.
// Warp/barrier-dependent preprocessing is adapted explicitly; no runtime or
// reference routine is used by the production compression pipeline.
#ifndef DXTC_SOURCE_CPU_H
#define DXTC_SOURCE_CPU_H
namespace source_cpu {
struct float4 {float x,y,z,w;};
struct uint4 {uint x,y,z,w;};
static int logical_lane;
static int omp_get_thread_num() {return logical_lane;}
static int omp_get_team_num() {return 0;}
#include "../dxtc2-omp/kernel.cpp"

static void compress(const uint* pixels,const uint* permutations,uint result[2]) {
  float4 input[16],sums[16],sorted[16];
  for (int i=0;i<16;++i) {
    input[i]={float(pixels[i]&255)*(1.f/255.f),float((pixels[i]>>8)&255)*(1.f/255.f),
              float((pixels[i]>>16)&255)*(1.f/255.f),0.f};
    sums[i]=input[i];
  }
  // Reconstruct each lane's source butterfly independently rather than
  // calling the production collective or reading a partial shared stage.
  for (int lane=0;lane<16;++lane) {
    float4 work[16];
    for (int i=0;i<16;++i) work[i]=input[lane^i];
    for (int stride=8;stride;stride>>=1)
      for (int i=0;i<stride;++i) work[i]+=work[i+stride];
    sums[lane]=work[0];
  }
  float cov[96];
  for (int i=0;i<16;++i) {
    float4 diff=input[i]-sums[i]*float4{.0625f,.0625f,.0625f,.0625f};
    cov[i*6]=diff.x*diff.x;cov[i*6+1]=diff.x*diff.y;cov[i*6+2]=diff.x*diff.z;
    cov[i*6+3]=diff.y*diff.y;cov[i*6+4]=diff.y*diff.z;cov[i*6+5]=diff.z*diff.z;
  }
  for (int step=8;step;step>>=1) for (int i=0;i<step;++i)
    for (int k=0;k<6;++k) cov[i*6+k]+=cov[(i+step)*6+k];
  float4 axis=firstEigenVector(cov);
  float values[16];int order[16],xrefs[16];
  for (int i=0;i<16;++i) {
    values[i]=input[i].x*axis.x+input[i].y*axis.y+input[i].z*axis.z;
    order[i]=i;
  }
  // Independent stable insertion order; equal/NaN projections preserve
  // original order, equivalent to source rank and tie-resolution phases.
  for (int i=1;i<16;++i) {
    int v=order[i],j=i;
    while (j>0 && values[v]<values[order[j-1]]) {order[j]=order[j-1];--j;}
    order[j]=v;
  }
  for (int i=0;i<16;++i) {sorted[i]=input[order[i]];xrefs[order[i]]=i;}
  const float a4[4]={9.f,0.f,6.f,3.f},a3[4]={4.f,0.f,2.f,2.f};
  const int p4[4]={0x090000,0x000900,0x040102,0x010402};
  const int p3[4]={0x040000,0x000400,0x040101,0x010401};
  float errors[64];uint shared[160];uint4 best[64];
  for (logical_lane=0;logical_lane<64;++logical_lane)
    best[logical_lane]=evalAllPermutations(sorted,permutations,errors,sums[0],shared,a4,p4,a3,p3);
  // Source strict-less reduction tie priority is BIT-REVERSED lane order,
  // not lowest lane index. Scan that order as an independent argmin.
  int winner=0;
  for (int priority=1;priority<64;++priority) {
    int lane=0;
    for (int bit=0;bit<6;++bit) lane|=((priority>>bit)&1)<<(5-bit);
    if (errors[lane]<errors[winner]) winner=lane;
  }
  saveBlockDXT1(best[winner].x,best[winner].y,best[winner].z,xrefs,result,0);
}
}
#endif
