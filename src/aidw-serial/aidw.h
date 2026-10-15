#ifndef AIDW_SERIAL_H
#define AIDW_SERIAL_H
#define a1 1.5f
#define a2 2.f
#define a3 2.5f
#define a4 3.f
#define a5 3.5f
#define R_min 0.f
#define R_max 2.f
#define BLOCK_SIZE 256
#define EPS 1
// Optional diagnostic snapshots, never precomputed input to interpolation.
struct Trace { float observed, expected, statistic, membership, half_power, sum, weighted; };
void AIDW_Kernel(const float*,const float*,const float*,int,const float*,const float*,float*,int,float,const float*,Trace* = nullptr);
void AIDW_Kernel_Tiled(const float*,const float*,const float*,int,const float*,const float*,float*,int,float,const float*,Trace* = nullptr);
void source_reference(const float*,const float*,const float*,int,const float*,const float*,float*,int,float,const float*,Trace* = nullptr);
bool verify(const float*,const float*,int,float);
#endif
