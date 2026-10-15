#ifndef MD5HASH_SERIAL_STATE_IO_H
#define MD5HASH_SERIAL_STATE_IO_H
#include <cstdint>
#include <cstdio>
#include <cstdlib>
inline bool md5_state(int size,int pass,int model,int passes,int len,int base,int randomIndex,const unsigned char* randomKey,const unsigned int* randomDigest,int foundIndex,const unsigned char* foundKey,const unsigned int* foundDigest){
  const char* path=std::getenv("MD5_STATE_FILE");if(!path)return true;
  bool first=size==1&&pass==0;
  FILE* f=std::fopen(path,first?"wbx":"ab");if(!f){std::perror("MD5 state open");return false;}
  bool ok=true;
  if(first){std::uint32_t h[]={0x4d443531,1,(unsigned)model,(unsigned)passes};ok=std::fwrite(h,sizeof h,1,f)==1;}
  std::uint32_t shape[]={(unsigned)size,(unsigned)len,(unsigned)base,(unsigned)pass};
  ok=ok&&std::fwrite(shape,sizeof shape,1,f)==1&&std::fwrite(&randomIndex,4,1,f)==1&&std::fwrite(randomKey,1,8,f)==8&&std::fwrite(randomDigest,4,4,f)==4&&std::fwrite(&foundIndex,4,1,f)==1&&std::fwrite(foundKey,1,8,f)==8&&std::fwrite(foundDigest,4,4,f)==4;
  if(std::fclose(f))ok=false;
  if(!ok)std::fprintf(stderr,"MD5 state write failed\n");
  return ok;
}
#endif
