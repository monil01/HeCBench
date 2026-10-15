#pragma once
#include <cstdint>
#include "reducer.h"
// Outside timed work; these functions never write production inputs/outputs.
void audit_begin(const int64_t *h_idx, const void *h_src,
                 const int64_t *d_idx, const void *d_src,
                 int64_t n, int type, ReductionType op, int repeat);
void audit_output(const void *out, int iteration);
void audit_end(const void *ref, const void *out);
