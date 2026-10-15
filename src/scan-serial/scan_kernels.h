#ifndef SCAN_KERNELS_H
#define SCAN_KERNELS_H
#include <cstdint>
void scanBlocks(const char*,char*,int64_t,int,bool);
bool scanAudit(const char*,const char*,const char*,int64_t,int,int,bool,bool);
void scanBlocks(const short*,short*,int64_t,int,bool);
bool scanAudit(const short*,const short*,const short*,int64_t,int,int,bool,bool);
void scanBlocks(const int*,int*,int64_t,int,bool);
bool scanAudit(const int*,const int*,const int*,int64_t,int,int,bool,bool);
void scanBlocks(const long*,long*,int64_t,int,bool);
bool scanAudit(const long*,const long*,const long*,int64_t,int,int,bool,bool);
#endif
