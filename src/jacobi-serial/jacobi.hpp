#pragma once
#include <cstdint>
extern uint64_t work_updates,work_copies;
float jacobi_step(float*,const float*,int);
void jacobi_copy(const float*,float*,int);
bool converged(float,int,int,float);
extern int64_t capture_loop_ns;
void capture_begin(const float*,int,int,float);
void capture_before_copy(const float*,const float*,float,int);
void capture_error(float,int);
void capture_end(const float*,int);
