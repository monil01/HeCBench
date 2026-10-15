#ifndef RMSNORM_EVIDENCE_H
#define RMSNORM_EVIDENCE_H
#include <cstdio>
#include <cstddef>
struct Evidence {
  FILE* file=nullptr;
  float* first=nullptr;
  size_t count=0;
  bool writing=false;
  int records=0;
};
bool evidence_open(Evidence&,const char*,bool,int,int,int,const float*,const float*,const float*);
bool evidence_timed(Evidence&,int,int,const float*);
bool evidence_close(Evidence&);
#endif
