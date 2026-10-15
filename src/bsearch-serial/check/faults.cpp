// Test-only aligned allocation and optional evidence I/O faults.
#include <cstdlib>
#include <cstdio>
#include <cerrno>
extern "C" int __real_posix_memalign(void**,size_t,size_t);
extern "C" size_t __real_fwrite(const void*,size_t,size_t,FILE*);
extern "C" int __real_fclose(FILE*);
extern "C" int __wrap_posix_memalign(void **p,size_t alignment,size_t bytes) {
  static unsigned count=0;++count;const char *fail=std::getenv("BSEARCH_FAIL_ALLOC");
  if(fail&&count==std::strtoul(fail,nullptr,10))return ENOMEM;
  return __real_posix_memalign(p,alignment,bytes);
}
extern "C" size_t __wrap_fwrite(const void *p,size_t n,size_t m,FILE *f) {
  return std::getenv("BSEARCH_FAIL_WRITE")?0:__real_fwrite(p,n,m,f);
}
extern "C" int __wrap_fclose(FILE *f) {
  int code=__real_fclose(f);return std::getenv("BSEARCH_FAIL_CLOSE")?EOF:code;
}
