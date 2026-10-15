// Verifier-only original host expression, compiled -fwrapv deliberately.
// Defined two's-complement behavior; NOT ordinary undefined C++ parity.
#include "aggregate.h"
static_assert(sizeof(int)==4,"original int32 expected expression");
Word legacy_expected(int slots,int blocks,int repeat) {
  int expected=256/slots*blocks*repeat;
  return static_cast<Word>(expected);
}
