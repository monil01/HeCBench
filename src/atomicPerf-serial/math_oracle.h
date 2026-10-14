#ifndef ATOMIC_MATH_ORACLE_H
#define ATOMIC_MATH_ORACLE_H
// Diagnostic-only closed-form counts and binary ties-to-even rounding. No
// production kernel/source helper is called or included by this oracle.
#include <cmath>
#include <cstdint>
#include <climits>
#include <cstdio>
#include <cstdlib>
static long double binary_round(long double x,int precision) {
  if(x==0)return x;
  int exponent;frexpl(fabsl(x),&exponent);
  long double unit=ldexpl(1.L,exponent-precision),scaled=x/unit;
  long double low=floorl(scaled),fraction=scaled-low;
  if(fraction>.5L||(fraction==.5L&&fmodl(low,2.L)!=0))++low;
  return low*unit;
}
static long double expected_increment(long double value,uint64_t count,int kind) {
  if(kind==1) {
    long double result=value+count;
    if(result>INT_MAX||result<INT_MIN){fprintf(stderr,"Oracle: source signed-int overflow outside defined OMP domain\n");exit(2);}
    return result;
  }
  int precision=kind==0?53:24;
  long double limit=ldexpl(1.L,precision);
  while(count) {
    // Exact integer unit increments until the first positive precision plateau.
    if(value>=-limit&&value<=limit)return fminl(value+count,limit);
    long double next=binary_round(value+1,precision);
    if(next==value)return value;
    value=next;--count;
  }
  return value;
}
static uint64_t global_count(int family,uint64_t n,uint64_t repeat,unsigned slot) {
  if(family>=3)return 0;
  if(family==2)return slot<256&&repeat>slot?n*((repeat-1-slot)/256+1):0;
  unsigned width=family==0?256:32;
  return slot<width?repeat*(n/width+(slot<n%width)):0;
}
#endif
