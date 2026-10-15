// Test-only linker wrappers. Not part of production/default target.
#include <cstdio>
#include <cstdlib>
#include <new>
extern "C" void*__real__Znwm(size_t);
extern "C" size_t __real_fwrite(const void*,size_t,size_t,FILE*);
extern "C" int __real_fclose(FILE*);
extern "C" void*__wrap__Znwm(size_t n){
 static unsigned calls=0;++calls;const char*s=std::getenv("FAIL_ALLOC");
 if(s&&calls==std::strtoul(s,nullptr,10))throw std::bad_alloc();
 return __real__Znwm(n);
}
extern "C" size_t __wrap_fwrite(const void*p,size_t n,size_t m,FILE*f){if(std::getenv("FAIL_WRITE"))return 0;return __real_fwrite(p,n,m,f);}
extern "C" int __wrap_fclose(FILE*f){int r=__real_fclose(f);return std::getenv("FAIL_CLOSE")?EOF:r;}
