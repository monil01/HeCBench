#pragma once
#include <cstdint>
#include <cstddef>
struct Config {uint32_t rows,cols,ncases,ncontrols,threads,repeat;};
struct ColumnState {int cases[3],controls[3];float value;};
static_assert(sizeof(ColumnState)==28,"capture requires six int32 and FP32");
struct Work {uint64_t calls=0,teams=0,lanes=0,columns=0,reads=0;};
extern Work work;
void chi2_kernel(unsigned,unsigned,int,int,int,const unsigned char*,float*,ColumnState*);
ColumnState* capture_begin(const Config&,const unsigned char*);
void capture_call(const float*,unsigned);
void capture_end(const float*,int);
extern int64_t observer_ns;
bool native_verify(const float*,const float*,unsigned);
struct DiskHeader {uint32_t magic,version;Config config;uint64_t bytes;};
static_assert(sizeof(DiskHeader)==40,"disk header layout");
struct OracleStats {double max_source_math=0,max_vanilla_gap=0;uint64_t columns=0,samples=0;};
