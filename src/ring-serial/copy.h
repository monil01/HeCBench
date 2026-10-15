#pragma once
#include <cstddef>
#include <cstdint>
extern std::uint64_t copy_calls,copy_bytes;
void serial_copy(void* dst,const void* src,std::size_t bytes);
