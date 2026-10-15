// Test-only original CUDA helper compiled as CPU source (no device execution).
// Default production build does not depend on any sibling directory.
#include "../coordinates-cuda/utils.hpp"
void source_double(double x,double y,double ox,double oy,double*out){
 lonlat_2d<double> loc,origin;loc.x=x;loc.y=y;origin.x=ox;origin.y=oy;
 cartesian_2d<double> r=to_cartesian_functor<double>(origin)(loc);out[0]=r.x;out[1]=r.y;
}
void source_float(float x,float y,float ox,float oy,float*out){
 lonlat_2d<float> loc,origin;loc.x=x;loc.y=y;origin.x=ox;origin.y=oy;
 cartesian_2d<float> r=to_cartesian_functor<float>(origin)(loc);out[0]=r.x;out[1]=r.y;
}
