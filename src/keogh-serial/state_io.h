#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstddef>
inline void saveState(const char *name,const void *data,size_t bytes) {
  const char *dir=std::getenv("KEOGH_CAPTURE");
  if(!dir) return;
  char path[4096]; int n=std::snprintf(path,sizeof(path),"%s/%s",dir,name);
  if(n<0 || static_cast<size_t>(n)>=sizeof(path)) {
    std::fprintf(stderr,"Capture path too long\n"); std::exit(1);
  }
  FILE *f=std::fopen(path,"wbx");
  if(!f) { std::perror(path); std::exit(1); }
  bool good=std::fwrite(data,1,bytes,f)==bytes;
  if(std::fclose(f)!=0) good=false;
  if(!good) { std::fprintf(stderr,"Capture IO failed\n"); std::exit(1); }
}
