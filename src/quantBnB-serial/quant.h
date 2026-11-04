#ifndef QUANTBNB_SERIAL_H
#define QUANTBNB_SERIAL_H
#include <cstddef>
#include <cstdint>
float *default_code();
uint8_t quantize_one(float *table,float x);
uint8_t source_cpu(float *table,float x);
void initialize(size_t n,float *a,uint8_t *ref,float *table);
void quantize_kernel(size_t n,const float *a,uint8_t *out,float *table);
uint64_t physical_calls();
void record_field(const char *directory,const char *label,const char *field,const void *p,size_t bytes);
#endif
