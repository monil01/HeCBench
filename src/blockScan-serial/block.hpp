#ifndef SERIAL_BLOCK_SCAN_HPP
#define SERIAL_BLOCK_SCAN_HPP
#include <cstdint>
#include <cstddef>
constexpr int TILE=1024,WARP=32;
enum Algorithm {BLOCK_SCAN_RAKING,BLOCK_SCAN_RAKING_MEMOIZE,BLOCK_SCAN_WARP_SCANS};
struct Work {uint64_t blocks=0,kernels=0;};
struct Trace {int striped[TILE],blocked[TILE],scanned[TILE],stored[TILE+1];};
#if defined(__GNUC__) && !defined(__clang__)
#define BLOCK_OPAQUE __attribute__((noinline,noipa))
#else
#define BLOCK_OPAQUE __attribute__((noinline))
#endif
BLOCK_OPAQUE bool block_step(const int*,int*,unsigned,unsigned,Algorithm,Work*,Trace*);
bool BlockPrefixSumKernel(const int*,int*,unsigned,unsigned,unsigned,Algorithm,Work*);
int Initialize(int*,int*,int);
BLOCK_OPAQUE int* new_host(size_t);
struct CaseMeta {
 uint64_t id,algorithm,threads,items,aggregate,grid,repeat,warmups;
 uint64_t warm_first_blocks,warm_final_blocks,timed_final_blocks,unused_host_allocated;
 uint64_t warm_first_kernels,warm_final_kernels,timed_final_kernels;
};
static_assert(sizeof(CaseMeta)==120,"15 word native-endian metadata");
struct Snapshots {int warm_first[TILE+1],first_copied[TILE+1],warm_final[TILE+1],timed_final[TILE+1];};
#endif
