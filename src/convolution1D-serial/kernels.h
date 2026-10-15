#pragma once
#include <cstdint>
#define MAX_MASK_WIDTH 10
#define MAX_BLOCK_SIZE 1024
extern unsigned long long physical_calls[3];
// Existing source templates declared here; bodies are ONLY in kernels.cpp.
// Default separate-TU build (no LTO) keeps every physical kernel invocation.
template<typename T, int BLOCK_SIZE>
void conv1d(const T*,const T*,T*,int,int);
template<typename T, int BLOCK_SIZE>
void conv1d_tiled(const T*,const T*,T*,int,int);
template<typename T, int BLOCK_SIZE>
void conv1d_tiled_caching(const T*,const T*,T*,int,int);
