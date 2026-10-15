// Test-only array-new/write/close failures, never linked into default main.
#include <new>
#include <cstdlib>
#include <cstdio>
extern "C" void *__real__ZnamRKSt9nothrow_t(size_t,const std::nothrow_t&);
extern "C" size_t __real_fwrite(const void*,size_t,size_t,FILE*);
extern "C" int __real_fclose(FILE*);
extern "C" void *__wrap__ZnamRKSt9nothrow_t(size_t n,const std::nothrow_t &tag) {
  static unsigned count=0;++count;const char *p=std::getenv("ADJACENT_FAIL_ALLOC");
  if(p&&count==std::strtoul(p,nullptr,10))return nullptr;
  return __real__ZnamRKSt9nothrow_t(n,tag);
}
extern "C" size_t __wrap_fwrite(const void *p,size_t n,size_t m,FILE *f) {
  return std::getenv("ADJACENT_FAIL_WRITE")?0:__real_fwrite(p,n,m,f);
}
extern "C" int __wrap_fclose(FILE *f) {
  int code=__real_fclose(f);return std::getenv("ADJACENT_FAIL_CLOSE")?EOF:code;
}
