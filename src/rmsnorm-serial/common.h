#ifndef RMSNORM_COMMON_H
#define RMSNORM_COMMON_H
#include <cstddef>
float* make_random_float(size_t);
bool validate_result(const float*,const float*,const char*,size_t,float);
#endif
