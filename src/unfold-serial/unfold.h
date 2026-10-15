#pragma once
#include <cstdint>
void unfold_backward_internal(int*,const int*,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t);
uint64_t unfold_calls();
bool native_check(int,int,const int*,const int*);
