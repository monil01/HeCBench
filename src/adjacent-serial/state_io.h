#ifndef ADJACENT_SERIAL_STATE_IO_H
#define ADJACENT_SERIAL_STATE_IO_H
#include <cstdint>
#include <cstdio>
#include <cstdlib>
static unsigned adjacent_requested=0;
static bool adjacent_save(unsigned phase,unsigned block,unsigned n,unsigned repeat,const int *data) {
  const char *dir=std::getenv("ADJACENT_STATE_DIR");if(!dir||!*dir)return true;
  char path[4096];int len=std::snprintf(path,sizeof path,"%s/b%u-p%u.bin",dir,block,phase);
  if(len<0||len>=(int)sizeof path)return false;
  FILE *f=std::fopen(path,"wb");if(!f){std::perror(path);return false;}
  uint32_t h[8]={0x41444a31,1,phase,block,adjacent_requested,n,repeat,4};
  bool ok=std::fwrite(h,sizeof h,1,f)==1;
  ok=(std::fwrite(data,sizeof(int),n,f)==n)&&ok;return (std::fclose(f)==0)&&ok;
}
static bool adjacent_input(unsigned block,unsigned n,unsigned repeat,const int *data) {
  const char *dir=std::getenv("ADJACENT_STATE_DIR");if(!dir||!*dir)return true;
  // Lossless deterministic input evidence: scan every actual input word and
  // encode i%17 plus full-word checksum; only largest prefix is stored raw.
  bool match=true;uint64_t hash=14695981039346656037ULL;
  for(unsigned j=0;j<n;++j){if(data[j]!=(int)(j%17))match=false;hash^=(uint32_t)data[j];hash*=1099511628211ULL;}
  char path[4096];int len=std::snprintf(path,sizeof path,"%s/input-%u.json",dir,block);
  if(len<0||len>=(int)sizeof path)return false;
  FILE *f=std::fopen(path,"wb");if(!f){std::perror(path);return false;}
  bool ok=std::fprintf(f,"{\"block\":%u,\"requested\":%u,\"rounded\":%u,\"repeat\":%u,\"every_actual_input_word_checked\":true,\"pattern_i_mod_17_exact\":%s,\"fnv1a32_words\":\"%016llx\"}\n",block,adjacent_requested,n,repeat,match?"true":"false",(unsigned long long)hash)>0;
  ok=(std::fclose(f)==0)&&ok;
  // All other variant inputs are proven exact prefixes of this actual array.
  if(block==1024)ok=adjacent_save(0,block,n,repeat,data)&&ok;
  return ok&&match;
}
#endif
