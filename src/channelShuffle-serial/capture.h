#ifndef CHANNEL_SHUFFLE_CAPTURE_H
#define CHANNEL_SHUFFLE_CAPTURE_H
#include <cstdio>
#include <cstdint>
struct Field { uint32_t n, c, w, h, g, kind, count; };
bool field_header(FILE*, Field&, bool write);
bool field_block(FILE*, uint32_t*, unsigned count, bool write, uint64_t& bytes);
bool actual_field(FILE*, const Field&, const float*, bool write, uint64_t& bytes);
#endif
