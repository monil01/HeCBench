#include "evidence.h"
#include <cstring>
#include <cstdlib>

static bool field(Evidence& e,const char* name,const float* actual,uint64_t count,bool write) {
  char path[4096];
  int len=snprintf(path,sizeof(path),"%s/%s",e.dir,name);
  if(len<0 || size_t(len)>=sizeof(path)) return false;
  FILE* f=fopen(path,write?"wbx":"rb");
  if(!f) {perror("actual field");return false;}
  float buffer[16384];bool ok=true;
  for(uint64_t pos=0;pos<count;) {
    size_t chunk=count-pos<16384?count-pos:16384;
    if(write) ok=fwrite(actual+pos,4,chunk,f)==chunk;
    else ok=fread(buffer,4,chunk,f)==chunk && !memcmp(buffer,actual+pos,chunk*4);
    if(!ok) break;
    pos+=chunk;
  }
  if(!write && fgetc(f)!=EOF) ok=false;
  if(fclose(f)) ok=false;
  return ok;
}
bool evidence_open(Evidence& e,const char* dir,bool writing,int nd,int dim,int repeat,
                   uint64_t count,const float* actual_input) {
  uint64_t payload=count*4+(dim%2?0:uint64_t(nd)*(count/2)*4);
  if(payload+4096>14000000000ULL) {fprintf(stderr,"Evidence preflight exceeds14GB\n");return false;}
  e.dir=dir;e.writing=writing;e.count=count;
  e.expected=dim%2?0:3*nd-2;e.seen.assign(nd,0);
  char path[4096];
  int len=snprintf(path,sizeof(path),"%s/contract.bin",dir);
  if(len<0 || size_t(len)>=sizeof(path)) return false;
  e.journal=fopen(path,writing?"wbx":"rb");
  if(!e.journal) {perror("contract");return false;}
  uint64_t h[8]={0x474c5531,1,uint64_t(nd),uint64_t(dim),uint64_t(repeat),count,e.expected,123},disk[8];
  if(writing) {
    if(fwrite(h,8,8,e.journal)!=8) return false;
  } else {
    if(fread(disk,8,8,e.journal)!=8 || !disk[4]) return false;
    printf("Actual snapshot physical repeats=%llu; current physical repeats=%d; source computation never reads capture\n",
      static_cast<unsigned long long>(disk[4]),repeat);
    disk[4]=h[4];
    if(memcmp(h,disk,sizeof(h))) return false;
  }
  return field(e,"input.f32",actual_input,count,writing);
}
bool evidence_axis(Evidence& e,int input_dim,int axis,int m,int split,int n,const float* actual) {
  if(!e.journal) return true;
  bool fresh=!e.seen[axis];
  char name[64];snprintf(name,sizeof(name),"axis-%d.f32",axis);
  // Even aliases are verified against EVERY actual byte BEFORE output overwrite.
  if(!field(e,name,actual,e.count/2,e.writing && fresh)) return false;
  uint64_t record[7]={uint64_t(input_dim+1),uint64_t(axis),uint64_t(fresh),uint64_t(m),uint64_t(split),uint64_t(n),e.count/2},disk[7];
  if(e.writing) {
    if(fwrite(record,8,7,e.journal)!=7) return false;
  } else if(fread(disk,8,7,e.journal)!=7 || memcmp(record,disk,sizeof(record))) return false;
  e.seen[axis]=1;++e.records;
  printf("ACTUAL final axis=%d input_dim=%d words=%llu %s; every-byte source input/output checked\n",axis,input_dim,
    static_cast<unsigned long long>(e.count/2),fresh?"unique stored/compared":"alias bytecompared before overwrite");
  fflush(stdout);return true;
}
bool evidence_close(Evidence& e) {
  bool ok=true;
  if(e.journal) {
    ok=e.records==e.expected;
    if(!e.writing && fgetc(e.journal)!=EOF) ok=false;
    if(fclose(e.journal)) ok=false;
  }
  e.journal=nullptr;return ok;
}
