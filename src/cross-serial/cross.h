#ifndef CROSS_SERIAL_H
#define CROSS_SERIAL_H
#include <cstddef>
#include <cstdint>
void initialize(int dtype,int n,void *a,void *b);
void execute(int dtype,int variant,int n,void *out,const void *a,const void *b,
             int os=1,int as=1,int bs=1);
void source_cpu(int dtype,int n,void *out,const void *a,const void *b,
                int os=1,int as=1,int bs=1);
uint64_t call_count(int dtype,int variant);
size_t scalar_size(int dtype);
long double read_value(const void *p,size_t i,int dtype);
void record_field(const char *root,const char *label,int dtype,const char *field,
                  const void *p,size_t bytes);
#endif
