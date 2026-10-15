// Test-only allocation/I/O wrappers, never linked into production.
#include <cstdio>
#include <cstdlib>
#include <new>
static bool fail_alloc(){static unsigned n=0;++n;const char*s=std::getenv("FAIL_ALLOC");return s&&n==std::strtoul(s,nullptr,10);}
extern "C" void* __real__Znam(size_t);
extern "C" void* __real_malloc(size_t);
extern "C" size_t __real_fwrite(const void*,size_t,size_t,FILE*);
extern "C" int __real_fclose(FILE*);
extern "C" void* __wrap__Znam(size_t n){if(fail_alloc())throw std::bad_alloc();return __real__Znam(n);}
extern "C" void* __wrap_malloc(size_t n){return fail_alloc()?nullptr:__real_malloc(n);}
extern "C" size_t __wrap_fwrite(const void*p,size_t n,size_t m,FILE*f){if(std::getenv("FAIL_WRITE"))return 0;return __real_fwrite(p,n,m,f);}
extern "C" int __wrap_fclose(FILE*f){int r=__real_fclose(f);return std::getenv("FAIL_CLOSE")?EOF:r;}
