#ifndef ATAN2_SERIAL_KERNELS_H
#define ATAN2_SERIAL_KERNELS_H
void compute_f(int,const float*,const float*,float*);
void compute_i(int,const float*,const float*,int*);
void compute_s(int,const float*,const float*,short*);
void reference_f(int,const float*,const float*,float*);
void reference_i(int,const float*,const float*,int*);
void reference_s(int,const float*,const float*,short*);
#endif
