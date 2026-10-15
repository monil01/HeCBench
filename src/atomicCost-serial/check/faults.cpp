#include <cstdio>
#include <cstdlib>
static unsigned allocation=0;
extern "C" void* __real_malloc(size_t);
extern "C" void* __wrap_malloc(size_t n) {
  const char* fail=std::getenv("ATOMIC_FAIL_ALLOC");
  if(fail && ++allocation==unsigned(std::atoi(fail)))return nullptr;
  return __real_malloc(n);
}
extern "C" size_t __real_fwrite(const void*,size_t,size_t,FILE*);
extern "C" size_t __wrap_fwrite(const void* p,size_t s,size_t n,FILE* f) {
  return std::getenv("ATOMIC_FAIL_WRITE")?0:__real_fwrite(p,s,n,f);
}
extern "C" int __real_fclose(FILE*);
extern "C" int __wrap_fclose(FILE* f) {
  int value=__real_fclose(f);return std::getenv("ATOMIC_FAIL_CLOSE")?EOF:value;
}
