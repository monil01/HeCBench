#ifndef ATOMIC_CAS_CAPTURE_H
#define ATOMIC_CAS_CAPTURE_H
#include <cstdio>
#include "types.h"
struct Phase {U64 type,operation,calls,bound,host_before,copy_in,device_after,host_after;};
static_assert(sizeof(Phase)==64,"eight word phase format");
inline U64 type_id(const U64*){return 0;}
inline U64 type_id(const S64*){return 1;}
inline U64 type_id(const double*){return 2;}
inline bool write_phase(FILE* f,U64 type,U64 op,U64 calls,U64 before,U64 copy,U64 after,U64 host) {
  Phase p={type,op,calls,BOUND,before,copy,after,host};return !f || std::fwrite(&p,sizeof p,1,f)==1;
}
#endif
