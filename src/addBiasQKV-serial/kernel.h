#ifndef ADDBIAS_KERNEL_H
#define ADDBIAS_KERNEL_H
#include <cstdint>
#if defined(__GNUC__) && !defined(__clang__)
#define OPAQUE __attribute__((noinline,noipa))
#else
#define OPAQUE __attribute__((noinline))
#endif
struct Work { uint64_t calls=0, lanes=0, words=0; };
OPAQUE void kernel(uint8_t*, const uint8_t*, const uint16_t*, const float*, const float*, int, int, int, Work&);
#endif
