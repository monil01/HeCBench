#pragma once
#include <cstdint>
constexpr int DATA_N=1048576*32;
constexpr int ACCUM_N=32*256;
extern std::uint64_t kernel_calls,transfer_calls;
void reduce_kernel(float* out,const float* input,int n);
void copy_buffer(float* out,const float* input,int n);
void source_partials(float* out,const float* input,int n);
