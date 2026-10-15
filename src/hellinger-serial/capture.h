#ifndef HELLINGER_CAPTURE_H
#define HELLINGER_CAPTURE_H
#include <cstdio>
#include "types.h"
inline bool save_array(const char* dir,const char* name,const FP* data,size_t count) {
  char path[4096];int n=std::snprintf(path,sizeof path,"%s/%s",dir,name);
  if(n<0 || size_t(n)>=sizeof path)return false;
  FILE* f=std::fopen(path,"wb");if(!f){std::perror(path);return false;}
  bool ok=std::fwrite(data,sizeof(FP),count,f)==count;
  if(std::fclose(f)!=0)ok=false;
  return ok;
}
#endif
