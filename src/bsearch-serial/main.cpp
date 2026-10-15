// Modified serial host driver: separate original search passes, guarded inputs
// and optional full-state capture. No change to source search comparisons.
#include <cstdlib>
#include <chrono>
#include <iostream>
#include <cerrno>
#include <climits>
#include "kernels.h"
#include "state_io.h"

#ifndef Real_t 
#define Real_t float
#endif

template <typename T>
void bs ( const size_t aSize,
    const size_t zSize,
    const T *acc_a,  // N+1
    const T *acc_z,  // T
    size_t *acc_r,  // T
    const size_t n,
    const int repeat )
{
  auto start = std::chrono::steady_clock::now();
  for (int i= 0; i < repeat; i++) {
    kernel_BS<T>(acc_a,acc_z,acc_r,zSize,n);
  }
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::cout << "Average device execution time (bs1) " << (time * 1e-9f) / repeat << " (s)\n";
}

template <typename T>
void bs2 ( const size_t aSize,
    const size_t zSize,
    const T *acc_a,  // N+1
    const T *acc_z,  // T
    size_t *acc_r,  // T
    const size_t n,
    const int repeat )
{
  auto start = std::chrono::steady_clock::now();
  for (int i= 0; i < repeat; i++) {
    kernel_BS2<T>(acc_a,acc_z,acc_r,zSize,n);
  }
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::cout << "Average device execution time (bs2) " << (time * 1e-9f) / repeat << " (s)\n";
}

template <typename T>
void bs3 ( const size_t aSize,
    const size_t zSize,
    const T *acc_a,  // N+1
    const T *acc_z,  // T
    size_t *acc_r,  // T
    const size_t n,
    const int repeat )
{
  auto start = std::chrono::steady_clock::now();
  for (int i= 0; i < repeat; i++) {
    kernel_BS3<T>(acc_a,acc_z,acc_r,zSize,n);
  }
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::cout << "Average device execution time (bs3) " << (time * 1e-9f) / repeat << " (s)\n";
}

template <typename T>
void bs4 ( const size_t aSize,
    const size_t zSize,
    const T *acc_a,  // N+1
    const T *acc_z,  // T
    size_t *acc_r,  // T
    const size_t n,
    const int repeat )
{
  auto start = std::chrono::steady_clock::now();
  for (int i= 0; i < repeat; i++) {
    kernel_BS4<T>(acc_a,acc_z,acc_r,zSize,n);
  }
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::cout << "Average device execution time (bs4) " << (time * 1e-9f) / repeat << " (s)\n";
}

#ifdef DEBUG
bool verify(Real_t *a, Real_t *z, size_t *r, size_t aSize, size_t zSize, std::string msg)
{
  for (size_t i = 0; i < zSize; ++i)
  {
    // check result
    if (!(r[i] < aSize-1 && a[r[i]] <= z[i] && z[i] < a[r[i] + 1]))
    {
      std::cout << msg << ": incorrect result:" << std::endl;
      std::cout << "index = " << i << " r[index] = " << r[i] << std::endl;
      if(r[i]<aSize-1)std::cout << a[r[i]] << " <= " << z[i] << " < " << a[r[i] + 1] << std::endl;
      return false;
    }
    // clear result
    r[i] = 0xFFFFFFFF;
  }
  return true;
}
#endif

static size_t positive(const char *text,size_t limit) {
  if(!*text)return 0;
  for(const char *p=text;*p;++p)if(*p<'0'||*p>'9')return 0;
  errno=0;char *end;unsigned long long value=strtoull(text,&end,10);
  return errno||*end||value<1||value>limit?0:(size_t)value;
}

int main(int argc, char* argv[])
{
  if (argc != 3) {
    std::cout << "Usage ./main <number of elements> <repeat>\n";
    return 1;
  }

  size_t numElem = positive(argv[1],INT_MAX/2);
  int repeat = (int)positive(argv[2],INT_MAX);
  if(numElem<2||!repeat)return 1;

  srand(2);
  size_t aSize = numElem;
  size_t zSize = 2*aSize;
  Real_t *a = NULL;
  Real_t *z = NULL;
  size_t *r = NULL;
  int ea=posix_memalign((void**)&a, 1024, aSize * sizeof(Real_t));
  int ez=posix_memalign((void**)&z, 1024, zSize * sizeof(Real_t));
  int er=posix_memalign((void**)&r, 1024, zSize * sizeof(size_t));
  if(ea||ez||er||!a||!z||!r) {
    std::cerr<<"Allocation failed\n";free(a);free(z);free(r);return 1;
  }

  size_t N = aSize-1;

  // strictly ascending
  for (size_t i = 0; i < aSize; i++) a[i] = i;

  // lower = 0, upper = n-1
  for (size_t i = 0; i < zSize; i++) { 
    z[i] = rand() % N;
  }

  bool ok=bsearch_save(0,aSize,zSize,repeat,sizeof(Real_t),a,z,r);
  {
    bs(aSize, zSize, a, z, r, N, repeat);
    ok=bsearch_save(1,aSize,zSize,repeat,sizeof(Real_t),a,z,r)&&ok;
  
  #ifdef DEBUG
    ok=verify(a, z, r, aSize, zSize, "bs1")&&ok;
  #endif
  
    bs2(aSize, zSize, a, z, r, N, repeat);
    ok=bsearch_save(2,aSize,zSize,repeat,sizeof(Real_t),a,z,r)&&ok;
  
  #ifdef DEBUG
    ok=verify(a, z, r, aSize, zSize, "bs2")&&ok;
  #endif
  
    bs3(aSize, zSize, a, z, r, N, repeat);
    ok=bsearch_save(3,aSize,zSize,repeat,sizeof(Real_t),a,z,r)&&ok;
  
  #ifdef DEBUG
    ok=verify(a, z, r, aSize, zSize, "bs3")&&ok;
  #endif
  
    bs4(aSize, zSize, a, z, r, N, repeat);
    ok=bsearch_save(4,aSize,zSize,repeat,sizeof(Real_t),a,z,r)&&ok;
  
  #ifdef DEBUG
    ok=verify(a, z, r, aSize, zSize, "bs4")&&ok;
    ok=bsearch_save(5,aSize,zSize,repeat,sizeof(Real_t),a,z,r)&&ok;
  #endif
  }

  free(a);
  free(z);
  free(r);
  return ok?0:1;
}
