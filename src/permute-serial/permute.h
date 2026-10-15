#pragma once
#include <cstddef>
#include <cstdint>
void permuate_cpu(float*, float*, float*, float*, int, int, int, int);
void permute(float*, const float*, int, int, int, int, int);
uint64_t permute_calls();
