// Test-only allocation fault backend, never linked into production.
#include <cstdlib>
#include <cstddef>
extern "C" void* __real_malloc(std::size_t);
extern "C" void* __wrap_malloc(std::size_t n) {
  static int calls=0;++calls;
  const char* p=std::getenv("MHA_FAIL_ALLOC");
  if(p && std::atoi(p)==calls)return nullptr;
  return __real_malloc(n);
}
