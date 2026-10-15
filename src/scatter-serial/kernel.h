#pragma once
#include <cstdint>
#include "TensorInfo.h"
#include "reducer.h"
template <typename scalar_t, ReductionType REDUCE>
void scatter_kernel(const scalar_t *src_data,
                    const TensorInfo<int64_t, int64_t> index_info,
                    scalar_t *out_data, int E, int K, int N, int numel);
