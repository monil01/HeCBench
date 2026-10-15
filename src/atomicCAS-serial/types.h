#ifndef ATOMIC_CAS_TYPES_H
#define ATOMIC_CAS_TYPES_H
#include <climits>
#include <cfloat>
#include <cstdint>
#include <cstring>
#include <limits>
using U64=unsigned long long;
using S64=long long;
static_assert(sizeof(U64)==8 && sizeof(S64)==8 && sizeof(double)==8 && CHAR_BIT==8 && sizeof(long)==8 && ULONG_MAX==ULLONG_MAX && LONG_MAX==LLONG_MAX && LONG_MIN==LLONG_MIN && std::numeric_limits<double>::is_iec559,"Original LP64/IEEEbinary64 source contract");
constexpr unsigned NUM_BLOCKS=1024,BLOCK_SIZE=256,BOUND=NUM_BLOCKS*BLOCK_SIZE;
inline U64 bits(U64 x){return x;}
inline U64 bits(S64 x){U64 w;std::memcpy(&w,&x,8);return w;}
inline U64 bits(double x){U64 w;std::memcpy(&w,&x,8);return w;}
inline S64 signed_value(U64 w){S64 x;std::memcpy(&x,&w,8);return x;}
inline double double_value(U64 w){double x;std::memcpy(&x,&w,8);return x;}
U64 read_word(const void* address);
U64 cas_word(void* address,U64 compare,U64 publish);
U64 atomic_min(U64*,U64);S64 atomic_min(S64*,S64);double atomic_min(double*,double);
U64 atomic_max(U64*,U64);S64 atomic_max(S64*,S64);double atomic_max(double*,double);
U64 atomic_add(U64*,U64);S64 atomic_add(S64*,S64);double atomic_add(double*,double);
template<typename T>void atomicMinDerived(T*,unsigned,unsigned);
template<typename T>void atomicMaxDerived(T*,unsigned,unsigned);
template<typename T>void atomicAddDerived(T*,unsigned,unsigned);
extern template void atomicMinDerived<U64>(U64*,unsigned,unsigned);
extern template void atomicMinDerived<S64>(S64*,unsigned,unsigned);
extern template void atomicMinDerived<double>(double*,unsigned,unsigned);
extern template void atomicMaxDerived<U64>(U64*,unsigned,unsigned);
extern template void atomicMaxDerived<S64>(S64*,unsigned,unsigned);
extern template void atomicMaxDerived<double>(double*,unsigned,unsigned);
extern template void atomicAddDerived<U64>(U64*,unsigned,unsigned);
extern template void atomicAddDerived<S64>(S64*,unsigned,unsigned);
extern template void atomicAddDerived<double>(double*,unsigned,unsigned);
#endif
