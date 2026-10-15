/* Copyright 1993-2016 NVIDIA Corporation. All rights reserved.
 * Upstream source notice refers to the associated NVIDIA EULA; see NOTICE. */
#include "kernels.h"
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
bool state_io(const Word initial[10],const Word gpu[10],const Word final[10],int loops,const Counters&g,const Counters&c){
  const Word*fields[]={initial,gpu,final};const char*names[]={"initial","gpu","cpu"};
  for(int phase=0;phase<3;++phase){std::fprintf(stderr,"ATOMIC_SYSTEM_FIELDS %s",names[phase]);for(int i=0;i<10;++i)std::fprintf(stderr," %08x",unsigned(fields[phase][i]));std::fprintf(stderr,"\n");}
  std::fprintf(stderr,"ATOMIC_SYSTEM_SOURCE_COUNTS GPU_visits=%llu CPU_visits=%llu GPU_logical_ops=%llu CPU_logical_ops=%llu CPU_max_CAS_attempts=%llu CPU_min_CAS_attempts=%llu active_families=8 disabled4_5=0\n",(unsigned long long)g.visits,(unsigned long long)c.visits,(unsigned long long)(8*g.visits),(unsigned long long)(8*c.visits),(unsigned long long)c.max_attempts,(unsigned long long)c.min_attempts);
  const std::uint64_t expected=std::uint64_t(threads_per_block)*number_of_blocks*unsigned(loops);
  if(g.visits!=expected||c.visits!=expected||c.max_attempts!=expected||c.min_attempts!=expected)return false;
  const char*path=std::getenv("ATOMIC_SYSTEM_STATE_FILE");if(!path)return true;
  FILE*f=std::fopen(path,"rb");bool writing=false;
  if(!f){if(errno!=ENOENT)return false;f=std::fopen(path,"wbx");writing=true;}
  if(!f){std::perror("atomicSystemWide state open");return false;}
  const std::uint64_t lanes=threads_per_block*number_of_blocks;
  std::uint64_t header[12]={0x41535731,1,threads_per_block,number_of_blocks,unsigned(loops),lanes,2*lanes,g.visits,c.visits,c.max_attempts,c.min_attempts,8};
  bool ok=true;
  if(writing)ok=std::fwrite(header,sizeof header,1,f)==1;
  else{std::uint64_t old[12];ok=std::fread(old,sizeof old,1,f)==1&&std::memcmp(old,header,sizeof header)==0;}
  for(int phase=0;phase<3&&ok;++phase){if(writing)ok=std::fwrite(fields[phase],40,1,f)==1;else{Word old[10];ok=std::fread(old,40,1,f)==1&&std::memcmp(old,fields[phase],40)==0;}}
  if(!writing)ok=ok&&std::fgetc(f)==EOF&&!std::ferror(f);
  if(std::fclose(f))ok=false;
  std::fprintf(stderr,"ATOMIC_SYSTEM_STATE %s bytes=216 ok=%d\n",writing?"WRITE":"FULL_BYTE_COMPARE",int(ok));
  return ok;
}
