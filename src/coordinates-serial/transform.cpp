// Scalar projection of the source's Thrust per-element API, not GPU scheduling.
#include "functions.hpp"
void transform(const lonlat_2d<double>*in,cartesian_2d<double>*out,int n,lonlat_2d<double> origin){
 for(int i=0;i<n;++i)out[i]=element_double(origin,in[i]);
}
void transform(const lonlat_2d<float>*in,cartesian_2d<float>*out,int n,lonlat_2d<float> origin){
 for(int i=0;i<n;++i)out[i]=element_float(origin,in[i]);
}
