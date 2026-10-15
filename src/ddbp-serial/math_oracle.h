#ifndef DDBP_MATH_ORACLE_H
#define DDBP_MATH_ORACLE_H
#include <vector>
#include <stdint.h>
// Test-only fields, exactly the optional state layout. No production dependency.
struct DdbpState {
  uint64_t dims[7];double g[8];
  std::vector<double>volume,raw,integrated,slice,detX,detY,detZ,objX,objY,objZ,
    mapX,mapY,rotY,rotZ,tubeAngle,detAngle;
};
bool ddbp_read_state(const char *path,DdbpState &s);
uint64_t ddbp_math_check(const DdbpState &s,bool full_volume);
long double ddbp_source_integral(const double *raw,int nx,int ny,int np,int row,int col);
#endif
