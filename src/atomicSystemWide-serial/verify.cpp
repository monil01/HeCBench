/* Copyright 1993-2016 NVIDIA Corporation. All rights reserved.
 * Upstream source notice refers to the associated NVIDIA EULA; see NOTICE. */
#include "kernels.h"
#include <cstdio>
bool verify(const Word state[10],int len,int loops){
  Word val=0;
  for(std::uint64_t i=0;i<std::uint64_t(len)*unsigned(loops);++i)val+=Word(10);
  if(val!=state[0]){std::printf("atomicAdd failed val = %d testData = %d\n",int(signed_word(val)),int(signed_word(state[0])));return false;}
  bool found=false;
  for(int i=0;i<len;++i)if(Word(i)==state[1]){found=true;break;}
  if(!found){std::printf("atomicExch failed\n");return false;}
  std::int32_t maxval=-256;
  for(int i=0;i<len;++i)maxval=maxval<i?i:maxval;
  if(maxval!=signed_word(state[2])){std::printf("atomicMax failed\n");return false;}
  std::int32_t minval=256;
  for(int i=0;i<len;++i)minval=minval<i?minval:i;
  if(minval!=signed_word(state[3])){std::printf("atomicMin failed\n");return false;}
  // Source slots4/5 checks are disabled, just as their operations are.
  found=false;
  for(int i=0;i<len;++i)if(Word(i)==state[6]){found=true;break;}
  if(!found){std::printf("atomicCAS failed\n");return false;}
  val=0xff;
  for(int i=0;i<len;++i)val&=Word(2)*Word(i)+Word(7);
  if(val!=state[7]){std::printf("atomicAnd failed\n");return false;}
  val=0;
  for(int i=0;i<len;++i)val|=projected_shift(Word(i));
  if(val!=state[8]){std::printf("atomicOr failed\n");return false;}
  val=0xff;
  // Preserve source once-per-tid XOR predicate, not loops times. For the
  // actual32768tid range its XOR is0 for either inner-loop parity.
  for(int i=0;i<len;++i)val^=Word(i);
  if(val!=state[9]){std::printf("atomicXor failed\n");return false;}
  return true;
}
