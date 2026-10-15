#include "copy.h"
#include <cstring>
std::uint64_t copy_calls=0,copy_bytes=0;
#if defined(__GNUC__)
__attribute__((noinline,noipa))
#endif
void serial_copy(void* dst,const void* src,std::size_t bytes) {
  ++copy_calls;copy_bytes+=bytes;
  // Defined exact-alias single-slot projection; multi-slot storage is disjoint.
  std::memmove(dst,src,bytes);
}
