#pragma once
#include <cstddef>
#include <cstdint>
void audit_initialize();
void audit_begin(size_t n,int width,int vec,int repeat);
void audit_draw(int draw,const void *actual,size_t index);
void source_cpu_copy(const void *in,void *ref,size_t n,int width);
void audit_inputs(const void *host,const void *device,const void *ref);
void audit_stage(const void *host_input,const void *device_input,const void *device_output,
                 const void *host_output,const void *ref,int stage);
