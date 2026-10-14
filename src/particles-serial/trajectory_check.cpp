// Standalone untimed full original-source replay, never production physics.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <chrono>
#include <cstring>
#include <vector>
#include "particles.h"
#include "source_cpu.h"

int main(int argc,char** argv) {
  if (argc!=2) {fprintf(stderr,"Usage: trajectory_check native.state\n");return 1;}
  FILE* f=fopen(argv[1],"rb");
  char magic[8];unsigned h[4];
  if (!f || fread(magic,8,1,f)!=1 || memcmp(magic,"PARTS01",8) || fread(h,sizeof(h),1,f)!=1 ||
      h[0]!=NUM_PARTICLES || h[1]!=GRID_SIZE*GRID_SIZE*GRID_SIZE || !h[2] || h[3]!=GRID_SIZE) return 1;
  unsigned N=h[0],C=h[1],steps=h[2];
  std::vector<source_cpu::float4> actualPos(N),actualVel(N),actualRP(N),actualRV(N);
  std::vector<unsigned> actualHash(N),actualIndex(N),actualStart(C),actualEnd(C);
  bool read=fread(actualPos.data(),16,N,f)==N && fread(actualVel.data(),16,N,f)==N &&
    fread(actualRP.data(),16,N,f)==N && fread(actualRV.data(),16,N,f)==N &&
    fread(actualHash.data(),4,N,f)==N && fread(actualIndex.data(),4,N,f)==N &&
    fread(actualStart.data(),4,C,f)==C && fread(actualEnd.data(),4,C,f)==C;
  fclose(f);if (!read) return 1;
  std::vector<source_cpu::float4> pos(N),vel(N),rp(N),rv(N);
  std::vector<unsigned> hash(N),index(N),start(C),end(C);
  source_cpu::simParams_t p=source_cpu::standard_params();
  source_cpu::initGrid((float*)pos.data(),(float*)vel.data(),p.particleRadius,p.particleRadius*2.f,N);
  for (unsigned step=0;step<steps;++step) {
    source_cpu::integrateSystem(pos.data(),vel.data(),p,source_cpu::timestep,N);
    source_cpu::calcHash(hash.data(),index.data(),pos.data(),p,N);
    source_cpu::bitonicSort(hash.data(),index.data(),hash.data(),index.data(),1,N,0);
    source_cpu::reorder(start.data(),end.data(),rp.data(),rv.data(),hash.data(),index.data(),pos.data(),vel.data(),N,C);
    source_cpu::collide(vel.data(),rp.data(),rv.data(),index.data(),start.data(),end.data(),p,N,C);
    if ((step+1)%1000==0) {printf("SOURCE REPLAY %u/%u state updates\n",step+1,steps);fflush(stdout);}
  }
  size_t checked=0;
  const source_cpu::float4* a[4]={actualPos.data(),actualVel.data(),actualRP.data(),actualRV.data()};
  const source_cpu::float4* b[4]={pos.data(),vel.data(),rp.data(),rv.data()};
  const char* names[4]={"position","velocity","sorted_position","sorted_pre_collision_velocity"};
  for (int field=0;field<4;++field) for (unsigned i=0;i<N;++i) for (int c=0;c<4;++c) {
    float x=((const float*)(a[field]+i))[c],y=((const float*)(b[field]+i))[c];
    ++checked;
    if (!std::isfinite(x) || !std::isfinite(y) || memcmp(&x,&y,4)) {
      fprintf(stderr,"SOURCE FINAL FAIL field=%s particle=%u component=%d actual=%.9g source=%.9g\n",names[field],i,c,x,y);return 1;
    }
  }
  for (unsigned i=0;i<N;++i) {
    checked+=2;
    if (hash[i]!=actualHash[i] || index[i]!=actualIndex[i]) {fprintf(stderr,"SOURCE FINAL FAIL hash/index%u\n",i);return 1;}
  }
  for (unsigned c=0;c<C;++c) {
    checked+=2;
    unsigned expectedEnd=start[c]==0xffffffffU?0xffffffffU:end[c];
    if (actualStart[c]!=start[c] || actualEnd[c]!=expectedEnd) {fprintf(stderr,"SOURCE FINAL FAIL cell%u\n",c);return 1;}
  }
  printf("FULL ORIGINAL SOURCE REPLAY PASS updates=%u particles=%u cells=%u all_final_fields=%zu exactFP32bits/integers\n",steps,N,C,checked);
  printf("Empty-cell end artifacts canonicalized only in serialization; original workspace untouched. No GPU-match claim.\n");
}
