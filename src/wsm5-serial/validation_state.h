#ifndef WSM5_VALIDATION_STATE_H
#define WSM5_VALIDATION_STATE_H
#include <vector>
#include <cstddef>
enum { F_TH,F_PII,F_Q,F_QC,F_QI,F_QR,F_QS,F_DEN,F_P,F_DELZ,
       F_RAIN,F_RAINNCV,F_SR,F_SNOW,F_SNOWNCV };
struct WsmState {
  int nx,ny,nz;
  std::vector<float> a[15];
  WsmState(int x,int y,int z):nx(x),ny(y),nz(z) {
    for(int f=0;f<15;++f) {
      a[f].assign(count(f)+16,-12345.f);
      for(size_t i=0;i<count(f);++i) a[f][i]=0.001f;
    }
  }
  size_t count(int f) const { return (size_t)nx*ny*(f<10?nz:1); }
};
void source_step(WsmState&,float);
#define STATE_ARGUMENTS(s,dt) \
 (s).a[0].data(),(s).a[1].data(),(s).a[2].data(),(s).a[3].data(), \
 (s).a[4].data(),(s).a[5].data(),(s).a[6].data(),(s).a[7].data(), \
 (s).a[8].data(),(s).a[9].data(),(s).a[10].data(),(s).a[11].data(), \
 (s).a[12].data(),(s).a[13].data(),(s).a[14].data(),(dt), \
 1,(s).nx,1,(s).ny,1,(s).nz, \
 1,(s).nx,1,(s).ny,1,(s).nz, \
 1,(s).nx,1,(s).ny,1,(s).nz, \
 ((s).nx+7)/8,((s).ny+7)/8
#endif
