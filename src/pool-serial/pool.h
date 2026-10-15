#ifndef SERIAL_POOL_H
#define SERIAL_POOL_H
#include <cstddef>
struct Shape { int batch,channels,ih,iw,oh,ow,repeat; };
inline int input_count(const Shape &s) { return s.batch*s.channels*s.ih*s.iw; }
inline int output_count(const Shape &s) { return s.batch*s.channels*s.oh*s.ow; }
void pool_kernel(const float *,const float *,const float *,float *,const Shape &,bool=false,bool=true);
void pool_source(const float *,const float *,const float *,float *,const Shape &,bool=false,bool=true);
bool pool_capture(const float *,const float *,const float *,const float *,const float *,const Shape &);
#endif
