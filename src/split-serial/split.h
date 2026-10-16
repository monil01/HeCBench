#ifndef SERIAL_SPLIT_H
#define SERIAL_SPLIT_H
#include <cstdint>
void split_blocks(unsigned int *out,int n);
std::uint64_t split_calls();
void split_source_stages(unsigned *keys);
#endif
