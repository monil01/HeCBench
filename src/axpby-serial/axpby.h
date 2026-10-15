#ifndef SERIAL_AXPBY_H
#define SERIAL_AXPBY_H
#include <cstdint>
#include <cstddef>
struct Tensor { float *x=nullptr,*y=nullptr,*out=nullptr;int64_t length=0; };
struct Work {uint64_t launches=0,blocks=0,lanes=0,valid=0,arithmetic=0,packets=0;};
Work axpby_kernel(Tensor *,int,int,float,float,int,int &);
void axpby_source(const Tensor *,int,float,float,float **);
struct Capture;
Capture *capture_open(Tensor *,int);
bool capture_outputs(Capture *,const Tensor *,int,int,const Work &,int,bool);
bool capture_close(Capture *);
#endif
