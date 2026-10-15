// Plain single-threaded logical CAS, NOT a CPU atomic or concurrency primitive.
// Opaque TU ensures each source load/compare/publish remains an actual call.
#include "types.h"
U64 read_word(const void* address){U64 word;std::memcpy(&word,address,8);return word;}
U64 cas_word(void* address,U64 compare,U64 publish) {
  U64 observed;std::memcpy(&observed,address,8);
  if(observed==compare)std::memcpy(address,&publish,8);
  return observed;
}
