#pragma once
#include <cstdint>
#include <cstdio>
#include <limits>
static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559,"IEEE binary32 required");
constexpr int DET_N=11;
struct Record { std::uint32_t call; std::int32_t info; float matrix[121]; float diagonal[11]; float product; float result; };
extern const float original_matrix[121];
int factor_lower(float* a,int n);
float diagonal_product(const float* a,int n,float* diagonal);
bool mathematical_check(const float* input,const Record& actual,int n,bool verbose);
