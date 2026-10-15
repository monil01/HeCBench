#pragma once
#include <cstdint>
#include <climits>
static_assert(sizeof(float)==4 && sizeof(int)==4 && CHAR_BIT==8,"source32-bit words required");
void bcast_xor(int*,int);
void bcast_pattern(int,int*,int);
void transpose_shfl(float*,const float*,int,int);
void matrixTransposeCPUReference(float*,const float*,unsigned,unsigned);
uint64_t broadcast_calls(int,bool);
uint64_t transpose_calls(int);
