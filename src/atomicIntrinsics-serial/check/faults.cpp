#include <cstdio>
#include <cstdlib>
#include <cstring>
extern "C" size_t __real_fwrite(const void*,size_t,size_t,FILE*);
extern "C" size_t __wrap_fwrite(const void* p,size_t s,size_t n,FILE* f) {
  return std::getenv("ATOMIC_FAIL_WRITE") ? 0 : __real_fwrite(p,s,n,f);
}
extern "C" int __real_fclose(FILE*);
extern "C" int __wrap_fclose(FILE* f) {
  int result=__real_fclose(f);
  return std::getenv("ATOMIC_FAIL_CLOSE") ? EOF : result;
}
