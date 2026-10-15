// Link wrappers for tests only; never linked into default main.
#include <cstdlib>
#include <cstdio>
extern "C" void *__real_malloc(size_t);
extern "C" size_t __real_fwrite(const void*,size_t,size_t,FILE*);
extern "C" int __real_fclose(FILE*);
extern "C" void *__wrap_malloc(size_t n) {
  static unsigned count=0;++count;const char *p=std::getenv("ATAN2_FAIL_ALLOC");
  return p&&count==std::strtoul(p,nullptr,10)?nullptr:__real_malloc(n);
}
extern "C" size_t __wrap_fwrite(const void *p,size_t n,size_t m,FILE *f) {
  return std::getenv("ATAN2_FAIL_WRITE")?0:__real_fwrite(p,n,m,f);
}
extern "C" int __wrap_fclose(FILE *f) {
  int code=__real_fclose(f);return std::getenv("ATAN2_FAIL_CLOSE")?EOF:code;
}
