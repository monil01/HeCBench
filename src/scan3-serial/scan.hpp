#pragma once
#include <cstddef>
#include <cstdint>
struct Work {
  uint64_t thrust_calls=0,cub_queries=0,cub_allocs=0,cub_calls=0,cub_frees=0;
  uint64_t additions=0,workspace_writes=0,published=0;
};
extern Work work;
void thrust_scalar(float*,const float*,unsigned);
size_t cub_workspace_bytes(unsigned);
void cub_scalar(float*,const float*,unsigned);
void observe_begin(const float*,const float*,unsigned,unsigned);
void observe_call(const float*,unsigned,unsigned);
void observe_end(bool,bool);
extern int64_t observer_ns;
