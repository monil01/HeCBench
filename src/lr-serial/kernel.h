#ifndef LR_KERNEL_H
#define LR_KERNEL_H
#include "linear.h"
// Separate TU, no LTO: each source repeat physically calls each kernel.
void linear_regression(int nTeams, const float2 *dataset, float4 *result);
void rsquared(int nTeams, const float2 *dataset, float mean,
              float2 equation, float2 *result);
#endif
