#ifndef SS_SERIAL_KERNELS_H
#define SS_SERIAL_KERNELS_H
#include "StringSearch.h"
typedef unsigned int uint;
bool searchNaive(const uchar*,uint,const uchar*,uint,uint*,uint*,uint,uint);
bool searchLoadBalance(const uchar*,uint,const uchar*,uint,uint*,uint*,uint,uint,bool);
int compare(const uchar*,const uchar*,uint);
#ifdef SS_PHASE_AUDIT
void ssPhaseAudit(unsigned,uint,uint,uint);
#endif
#endif
