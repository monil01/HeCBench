#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <iostream>
#include <fstream>
#include <vector>
#include <chrono>

typedef unsigned int T;

template<typename T>
struct vec4 {
  T x;
  T y;
  T z;
  T w;
};

void verifySort(const T *keys, const size_t size)
{
  bool passed = true;
  for (size_t i = 0; i < size - 1; i++)
  {
    if (keys[i] > keys[i + 1])
    {
      passed = false;
#ifdef VERBOSE_OUTPUT
      std::cout << "Idx: " << i;
      std::cout << " Key: " << keys[i] << "\n";
#endif
      break;
    }
  }
  if (passed)
    std::cout << "PASS" << std::endl;
  else
    std::cout << "FAIL" << std::endl;
}


#include <cerrno>
#include <climits>
#include "sort_reduce.h"
#include "sort_top_scan.h"
#include "sort_bottom_scan.h"

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static void radix_sort(T *idata,T *odata,size_t size,T *counts)
{
  for(unsigned shift=0;shift<32;shift+=4) {
    bool even=(shift/4)%2==0;
    T *in=even?idata:odata,*out=even?odata:idata;
    sort_reduce(in,size,shift,counts);
    sort_top_scan(counts);
    sort_bottom_scan(in,out,size,shift,counts);
  }
}

static int integer_arg(const char *text,bool allow_zero)
{
  char *end=nullptr;errno=0;
  long value=strtol(text,&end,10);
  if(errno || end==text || *end || value<(allow_zero?0:1) || value>INT_MAX) return -1;
  return int(value);
}

int main(int argc,char **argv)
{
  static_assert(sizeof(T)==4,"original32-bit unsigned keys");
  if(argc!=3) { printf("Usage: %s <problem size> <number of passes>\n.",argv[0]);return 1; }
  int select=integer_arg(argv[1],true),passes=integer_arg(argv[2],false);
  if(select<0 || select>3 || passes<1) { fprintf(stderr,"Invalid selector or pass count\n");return 1; }
  int probSizes[4]={1,8,32,64};
  size_t size=size_t(probSizes[select])*1024*1024/sizeof(T),bytes=size*sizeof(T);
  T *idata=static_cast<T*>(malloc(bytes)),*odata=static_cast<T*>(malloc(bytes));
  T *counts=static_cast<T*>(malloc(sizeof(T)*64*16));
  if(!idata || !odata || !counts) { free(idata);free(odata);free(counts);return 1; }
  std::cout<<"Initializing host memory."<<std::endl;
  for(size_t i=0;i<size;++i) { idata[i]=i%16;odata[i]=size-i; }
  std::cout<<"Running benchmark with input array length "<<size<<std::endl;
  double time=0;
  for(int pass=0;pass<passes;++pass) {
    auto start=std::chrono::steady_clock::now();
    radix_sort(idata,odata,size,counts);
    auto stop=std::chrono::steady_clock::now();
    time+=std::chrono::duration_cast<std::chrono::nanoseconds>(stop-start).count();
  }
  printf("Average elapsed time per pass %lf (s)\n",time*1e-9/passes);
  verifySort(odata,size); // Original penultimate-buffer native check retained.
  bool correct=true;
  for(size_t i=0;i<size;++i) {
    T expected=T(i/(size/16)); // Independent exact full input multiset.
    if(idata[i]!=expected || odata[i]!=expected) { correct=false;break; }
  }
  if(!correct) fprintf(stderr,"FAIL: full32-bit output or nibble multiset\n");
  free(idata);free(odata);free(counts);
  return correct?0:1;
}
