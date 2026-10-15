#ifndef ATOMIC_REDUCTION_SERIAL_STATE_IO_H
#define ATOMIC_REDUCTION_SERIAL_STATE_IO_H
#include <cstdint>
#include <cstdio>
#include <cstdlib>
inline bool reduction_state(const int* array,int size,int repeat,int checksum,const int* results){
  const char* path=std::getenv("ATOMIC_REDUCTION_STATE_FILE");if(!path)return true;
  FILE* f=std::fopen(path,"wbx");if(!f){std::perror("Reduction capture open");return false;}
  std::uint32_t h[5]={0x41524431,1,(unsigned)size,(unsigned)repeat,21};
  bool ok=std::fwrite(h,sizeof h,1,f)==1&&std::fwrite(array,4,size,f)==std::size_t(size)&&std::fwrite(&checksum,4,1,f)==1&&std::fwrite(results,4,21,f)==21;
  if(std::fclose(f))ok=false;
  if(!ok)std::fprintf(stderr,"Reduction capture write failed\n");
  return ok;
}
#endif
