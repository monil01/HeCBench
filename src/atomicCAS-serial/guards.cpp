// Test-only linker wrappers; not part of the benchmark.
#include <cstdio>
#include <cstdlib>
extern "C" void* __real_malloc(size_t);
extern "C" size_t __real_fwrite(const void*,size_t,size_t,FILE*);
extern "C" int __real_fclose(FILE*);
extern "C" void* __wrap_malloc(size_t n){
 static unsigned calls=0;++calls;const char*s=std::getenv("FAIL_ALLOC");
 if(s&&calls==std::strtoul(s,nullptr,10))return nullptr;return __real_malloc(n);
}
extern "C" size_t __wrap_fwrite(const void*p,size_t s,size_t n,FILE*f){
 if(std::getenv("FAIL_WRITE"))return 0;return __real_fwrite(p,s,n,f);
}
extern "C" int __wrap_fclose(FILE*f){int r=__real_fclose(f);return std::getenv("FAIL_CLOSE")?EOF:r;}
