#pragma once
#include <cstdint>
#include <cstddef>
#include <climits>
#include <limits>
static_assert(CHAR_BIT==8 && sizeof(float)==4 && sizeof(double)==8 && INT8_MIN==-128 && INT16_MIN==-32768 && INT32_MIN==(-2147483647-1),"source word model");
static_assert(std::numeric_limits<float>::is_iec559 && std::numeric_limits<double>::is_iec559,"IEEE source floats");
size_t type_width(int);
void source_initialize(int,int64_t,int64_t*,void*);
bool source_native_check(int,int64_t,const void*);
void scatter_copy(int,int64_t,const int64_t*,const void*,void*);
uint64_t scatter_calls(int);
