#include "evidence.h"
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cstdio>

static bool words(Evidence& e,const float* data,size_t n) {
  if(e.writing) return fwrite(data,4,n,e.file)==n;
  float buffer[4096];
  for(size_t pos=0;pos<n;) {
    size_t chunk=n-pos<4096?n-pos:4096;
    if(fread(buffer,4,chunk,e.file)!=chunk || memcmp(buffer,data+pos,chunk*4)) return false;
    pos+=chunk;
  }
  return true;
}
bool evidence_open(Evidence& e,const char* path,bool writing,int n,int h,int repeat,
                   const float* inp,const float* gamma,const float* ref) {
  e.writing=writing;e.count=size_t(n)*h;
  // Per-file conservative ceiling; both standard captures together151,241,152B.
  // Preflight before opening or writing, leaving ample room inside500MB total.
  if(e.count>UINT32_MAX || e.count>(400000000ULL-size_t(h)*4-224)/12 ||
     size_t(h)*4+224>400000000ULL) return false;
  e.file=fopen(path,writing?"wbx":"rb");
  if(!e.file) {perror("evidence open");return false;}
  uint32_t header[8]={0x524d534e,1,uint32_t(n),uint32_t(h),uint32_t(repeat),12,0,4};
  uint32_t disk[8];
  bool ok=writing?fwrite(header,4,8,e.file)==8:
    fread(disk,4,8,e.file)==8 && !memcmp(header,disk,32);
  if(!ok || !words(e,inp,e.count) || !words(e,gamma,h) || !words(e,ref,e.count)) return false;
  e.first=static_cast<float*>(malloc(e.count*4));
  return e.first!=nullptr;
}
bool evidence_timed(Evidence& e,int family,int block,const float* actual) {
  if(!e.file) return true;
  uint32_t header[4]={uint32_t(family),uint32_t(block),uint32_t(e.records==0),uint32_t(e.count)};
  uint32_t disk[4];
  bool ok=e.writing?fwrite(header,4,4,e.file)==4:
    fread(disk,4,4,e.file)==4 && !memcmp(header,disk,16);
  if(!ok) return false;
  if(!e.records) {
    // Capture actual FIRST FINAL TIMED field, never the correctness warmup.
    memcpy(e.first,actual,e.count*4);
    if(!words(e,actual,e.count)) return false;
  } else if(memcmp(e.first,actual,e.count*4)) {
    fprintf(stderr,"Actual timed variant is not bit-equal: no silent deduplication\n");return false;
  }
  if(!e.writing && e.records && memcmp(e.first,actual,e.count*4)) return false;
  ++e.records;
  printf("Actual FINAL TIMED family=%d block=%d words=%zu %s; source validation complete\n",
    family,block,e.count,e.records==1?"stored/compared":"every-byte dedup compared");
  fflush(stdout);
  return true;
}
bool evidence_close(Evidence& e) {
  bool ok=true;
  if(e.file) {
    ok=e.records==12;
    if(!e.writing && fgetc(e.file)!=EOF) ok=false;
    if(fclose(e.file)) ok=false;
  }
  free(e.first);e.first=nullptr;e.file=nullptr;
  return ok;
}
