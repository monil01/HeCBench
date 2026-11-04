// SPDX-FileCopyrightText: Copyright (c) 2008-2025, NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// NVIDIA CCCL algorithm profile7bf38836cc667f3ba642bdf5f2abee02f1d0128c.
// Serial port of generic Feistel/flag-compaction shuffle. No historical toolkit
// identity or device scheduling claim; all operations below are unsigned/integer.
#pragma once
#include <array>
#include <cstdint>
#include <random>
#include <vector>
#include <stdexcept>
inline void restored_shuffle(std::vector<int>&values){
 std::minstd_rand generator(123);std::array<uint32_t,24>keys{};
 for(auto&key:keys){double unit=double(generator()-1)/2147483646.0;key=static_cast<uint32_t>(unit*4294967296.0);}
 uint64_t max_index=values.empty()?0:values.size()-1;unsigned bits=0;for(uint64_t x=max_index;x;x>>=1)++bits;if(bits<8)bits=8;
 unsigned left_bits=bits/2,right_bits=bits-left_bits;uint32_t left_mask=(uint32_t(1)<<left_bits)-1,right_mask=(uint32_t(1)<<right_bits)-1;
 std::vector<int>input(values);size_t output=0;
 for(uint64_t index=0;index<(uint64_t(1)<<bits);++index){
  uint32_t left=uint32_t(index>>right_bits),right=uint32_t(index&right_mask);
  for(uint32_t key:keys){uint64_t product=UINT64_C(0xD2B74407B1CE6E93)*left;uint32_t f=uint32_t(product>>32)^key,b=uint32_t(product);uint32_t next_left=f^right,next_right=(b<<(right_bits-left_bits))|(right>>left_bits);left=next_left&left_mask;right=next_right&right_mask;}
  uint64_t gather=(uint64_t(left)<<right_bits)|right;
  if(gather<values.size())values[output++]=input[size_t(gather)];
 }
 if(output!=values.size())throw std::runtime_error("restored shuffle output count");
}
