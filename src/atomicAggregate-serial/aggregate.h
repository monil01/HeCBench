#pragma once
#include <cstdint>
using Word=std::uint32_t;
extern std::uint64_t warp_visits;
void aggregate_warp(Word* state,int slots,int warp,Word returned[32]);
void aggregate_kernel(Word* state,int slots,int blocks,Word returned[32]);
Word legacy_expected(int slots,int blocks,int repeat); // verifier only, -fwrapv
