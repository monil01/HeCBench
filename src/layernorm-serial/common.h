#pragma once
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
void make_random_float(float*,size_t);
void validate_result(const float*,const float*,const char*,size_t,float tolerance=1e-4f);
