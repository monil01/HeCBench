// Link-time fault injection only; not linked into the benchmark executable.
#include <cstdlib>
#include <cstdio>
#include <cstddef>
extern "C" void *__real_malloc(size_t);
extern "C" void *__real_calloc(size_t,size_t);
extern "C" size_t __real_fwrite(const void*,size_t,size_t,FILE*);
extern "C" int __real_fclose(FILE*);
static bool fail_allocation() {
  static unsigned count=0;++count;
  const char *p=std::getenv("PHMM_FAIL_ALLOCATION");
  return p && count==std::strtoul(p,nullptr,10);
}
extern "C" void *__wrap_malloc(size_t n){return fail_allocation()?nullptr:__real_malloc(n);}
extern "C" void *__wrap_calloc(size_t n,size_t s){return fail_allocation()?nullptr:__real_calloc(n,s);}
extern "C" size_t __wrap_fwrite(const void *p,size_t n,size_t s,FILE *f) {
  if(std::getenv("PHMM_FAIL_WRITE"))return 0;
  return __real_fwrite(p,n,s,f);
}
extern "C" int __wrap_fclose(FILE *f) {
  int result=__real_fclose(f);return std::getenv("PHMM_FAIL_CLOSE")?EOF:result;
}
