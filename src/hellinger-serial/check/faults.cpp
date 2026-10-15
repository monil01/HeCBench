#include <new>
#include <cstdlib>
#include <cstdio>
static unsigned arrays=0;
void* operator new[](size_t n,const std::nothrow_t&) noexcept {
  const char* fail=std::getenv("HELLINGER_FAIL_ALLOC");
  if(fail && ++arrays==unsigned(std::atoi(fail)))return nullptr;
  return std::malloc(n);
}
void operator delete[](void* p) noexcept {std::free(p);}
void operator delete[](void* p,size_t) noexcept {std::free(p);}
extern "C" size_t __real_fwrite(const void*,size_t,size_t,FILE*);
extern "C" size_t __wrap_fwrite(const void* p,size_t s,size_t n,FILE* f){return std::getenv("HELLINGER_FAIL_WRITE")?0:__real_fwrite(p,s,n,f);}
extern "C" int __real_fclose(FILE*);
extern "C" int __wrap_fclose(FILE*f){int x=__real_fclose(f);return std::getenv("HELLINGER_FAIL_CLOSE")?EOF:x;}
