#ifndef GLU_EVIDENCE_H
#define GLU_EVIDENCE_H
#include <cstdio>
#include <cstdint>
#include <vector>
struct Evidence {
  const char* dir=nullptr;
  FILE* journal=nullptr;
  bool writing=false;
  uint64_t count=0,expected=0,records=0;
  std::vector<unsigned char> seen;
};
bool evidence_open(Evidence&,const char*,bool,int,int,int,uint64_t,const float*);
bool evidence_axis(Evidence&,int,int,int,int,int,const float*);
bool evidence_close(Evidence&);
#endif
