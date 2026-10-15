/*
 * Copyright 2010 by NVIDIA Corporation. All rights reserved. All
 * information contained herein is proprietary and confidential to NVIDIA
 * Corporation. Any use, reproduction, or disclosure without the written
 * permission of NVIDIA Corporation is prohibited.
 */
#include "types.h"
S64 atomic_min(S64* address,S64 val) {
  S64 ret=signed_value(read_word(address));
  while(val<ret){S64 old=ret;if((ret=signed_value(cas_word(address,bits(old),bits(val))))==old)break;}
  return ret;
}
U64 atomic_min(U64* address,U64 val) {
  U64 ret=read_word(address);
  while(val<ret){U64 old=ret;if((ret=cas_word(address,old,val))==old)break;}
  return ret;
}
S64 atomic_add(S64* address,S64 val) {
  S64 old,newdbl,ret=signed_value(read_word(address));
  do{old=ret;newdbl=old+val;}while((ret=signed_value(cas_word(address,bits(old),bits(newdbl))))!=old);
  return ret;
}
S64 atomic_max(S64* address,S64 val) {
  S64 ret=signed_value(read_word(address));
  while(val>ret){S64 old=ret;if((ret=signed_value(cas_word(address,bits(old),bits(val))))==old)break;}
  return ret;
}
U64 atomic_max(U64* address,U64 val) {
  U64 ret=read_word(address);
  while(val>ret){U64 old=ret;if((ret=cas_word(address,old,val))==old)break;}
  return ret;
}
U64 atomic_add(U64* address,U64 val) {
  U64 old,newdbl,ret=read_word(address);
  do{old=ret;newdbl=old+val;}while((ret=cas_word(address,old,newdbl))!=old);
  return ret;
}
double atomic_min(double* address,double val) {
  U64 ret=read_word(address);
  while(val<double_value(ret)){U64 old=ret;if((ret=cas_word(address,old,bits(val)))==old)break;}
  return double_value(ret);
}
double atomic_max(double* address,double val) {
  U64 ret=read_word(address);
  while(val>double_value(ret)){U64 old=ret;if((ret=cas_word(address,old,bits(val)))==old)break;}
  return double_value(ret);
}
double atomic_add(double* address,double val) {
  U64 old,newdbl,ret=read_word(address);
  do{old=ret;newdbl=bits(double_value(old)+val);}while((ret=cas_word(address,old,newdbl))!=old);
  return double_value(ret);
}
// Original three templates; every logical block/lane, source index+1.
template<typename T>void atomicMinDerived(T* res,unsigned blocks,unsigned lanes) {
  for(unsigned block=0;block<blocks;++block)for(unsigned lane=0;lane<lanes;++lane){int i=int(lane+block*lanes+1);atomic_min(res,(T)i);}
}
template<typename T>void atomicMaxDerived(T* res,unsigned blocks,unsigned lanes) {
  for(unsigned block=0;block<blocks;++block)for(unsigned lane=0;lane<lanes;++lane){int i=int(lane+block*lanes+1);atomic_max(res,(T)i);}
}
template<typename T>void atomicAddDerived(T* res,unsigned blocks,unsigned lanes) {
  for(unsigned block=0;block<blocks;++block)for(unsigned lane=0;lane<lanes;++lane){int i=int(lane+block*lanes+1);atomic_add(res,(T)i);}
}
template void atomicMinDerived<U64>(U64*,unsigned,unsigned);
template void atomicMinDerived<S64>(S64*,unsigned,unsigned);
template void atomicMinDerived<double>(double*,unsigned,unsigned);
template void atomicMaxDerived<U64>(U64*,unsigned,unsigned);
template void atomicMaxDerived<S64>(S64*,unsigned,unsigned);
template void atomicMaxDerived<double>(double*,unsigned,unsigned);
template void atomicAddDerived<U64>(U64*,unsigned,unsigned);
template void atomicAddDerived<S64>(S64*,unsigned,unsigned);
template void atomicAddDerived<double>(double*,unsigned,unsigned);
