// Test-only link wrappers; never linked into the production executable.
#include <cstdlib>
#include <cstdio>
extern "C" void *__real_malloc(size_t);
extern "C" size_t __real_fwrite(const void*,size_t,size_t,FILE*);
extern "C" int __real_fclose(FILE*);
extern "C" void *__wrap_malloc(size_t n) {
  static unsigned calls=0;++calls;const char *fail=std::getenv("ADAM_FAIL_ALLOC");
  return fail&&calls==std::strtoul(fail,nullptr,10)?nullptr:__real_malloc(n);
}
extern "C" size_t __wrap_fwrite(const void *p,size_t a,size_t b,FILE *f) {
  return std::getenv("ADAM_FAIL_WRITE")?0:__real_fwrite(p,a,b,f);
}
extern "C" int __wrap_fclose(FILE *f) {
  int result=__real_fclose(f);return std::getenv("ADAM_FAIL_CLOSE")?EOF:result;
}
