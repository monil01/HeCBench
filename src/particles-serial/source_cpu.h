// Actual original OMP scalar bodies compiled WITHOUT OpenMP execution.
// Diagnostic only; production never includes/calls this independent pipeline.
#ifndef PARTICLES_SOURCE_CPU_H
#define PARTICLES_SOURCE_CPU_H
#include <omp.h> // source header only, no OpenMP flags/runtime calls below
#undef PARTICLES_H
namespace source_cpu {
// Only unused original shared-memory reorder/network entry points need these
// names. Active reference reorder/network below explicitly cover ALL indices.
static int omp_get_thread_num() {return 0;}
static int omp_get_team_num() {return 0;}
#include "../particles-omp/main.cpp"
#include "../particles-omp/particles.cpp"
#define LOCAL_SIZE_LIMIT 512U
#include "../particles-omp/bitonicSort_kernels.cpp"

// Same source comparator and stages, but independent whole-array XOR-pair
// network representation instead of production512local/global/local dispatch.
void bitonicSort(unsigned* dstKey,unsigned* dstVal,unsigned* srcKey,unsigned* srcVal,
                 unsigned batch,unsigned N,unsigned dir) {
  if (N<2) return; // source no-op
  for (unsigned i=0;i<batch*N;++i) {dstKey[i]=srcKey[i];dstVal[i]=srcVal[i];}
  for (unsigned b=0;b<batch;++b)
    for (unsigned width=2;width<=N;width<<=1)
      for (unsigned gap=width/2;gap;gap>>=1)
        for (unsigned i=0;i<N;++i) {
          unsigned peer=i^gap;
          if (peer>i) {
            // Source large-array bottom512tiles ALWAYS start descending /
            // ascending alternation, independently of requested final dir.
            // Canonical all-level dir would sort keys correctly but scramble
            // equal-key particle IDs differently for final ascending sorts.
            unsigned base=(N>512 && width<=512)?0:(dir!=0);
            unsigned direction=base^((i&width)!=0);
            ComparatorPrivate(dstKey+b*N+i,dstVal+b*N+i,dstKey+b*N+peer,dstVal+b*N+peer,direction);
          }
        }
}
static simParams_t standard_params() {
  simParams_t p={};
  p.gridSize={GRID_SIZE,GRID_SIZE,GRID_SIZE};p.numCells=GRID_SIZE*GRID_SIZE*GRID_SIZE;p.numBodies=NUM_PARTICLES;
  p.particleRadius=fParticleRadius;p.colliderPos={1.2f,-.8f,.8f};p.colliderRadius=fColliderRadius;
  p.worldOrigin={1.f,-1.f,-1.f};float cell=p.particleRadius*2.f;p.cellSize={cell,cell,cell};
  p.spring=.5f;p.damping=.02f;p.shear=.1f;p.attraction=0.f;p.boundaryDamping=-.5f;
  p.gravity={0.f,-.0003f,0.f};p.globalDamping=1.f;
  return p;
}
static void reorder(unsigned* start,unsigned* end,float4* sortedPos,float4* sortedVel,
                    const unsigned* hash,const unsigned* index,const float4* pos,const float4* vel,
                    unsigned N,unsigned cells) {
  for (unsigned c=0;c<cells;++c) start[c]=0xffffffffU;
  unsigned begin=0;
  while (begin<N) {
    unsigned stop=begin+1;
    while (stop<N && hash[stop]==hash[begin]) ++stop;
    start[hash[begin]]=begin;end[hash[begin]]=stop;
    for (unsigned i=begin;i<stop;++i) {sortedPos[i]=pos[index[i]];sortedVel[i]=vel[index[i]];}
    begin=stop;
  }
}
}
#endif
