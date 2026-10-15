#pragma once
#include <cstddef>
#include <cstdint>
struct Work{uint64_t calls=0,teams=0,lanes=0,layers=0,cycles=0,reads=0,writes=0;};
extern Work work;
extern uint64_t source_calls;
void rotate_kernel(float*,int);
void source_rotate(float*,int);
uint32_t source_index_bits(uint32_t);
void validate_initial(const float*,int);
void validate_coordinates(const float*,const float*,int,unsigned);
void validate_bijection(int);
bool native_equal(const float*,const float*,size_t);
void observe_begin(float*,float*,int,int);
void observe_call(const float*,unsigned,unsigned);
void observe_end(bool);
extern int64_t observer_ns;
struct Header{uint32_t magic,version,n,repeat;};
struct Record{uint32_t stage,step,frame,is_new;uint64_t source_calls;Work work;};
struct Receipt{uint32_t tag,error,frames,reserved;uint64_t source_calls,checked_source,checked_production;Work work;};
static_assert(sizeof(Record)==80&&sizeof(Receipt)==96,"raw receipt format");
