// Lossless full graph/level evidence. Native snapshots occur after timer stops.
#include "capture.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
static void transfer(FILE*f,const void*p,size_t bytes,bool write){
  if(write){if(std::fwrite(p,1,bytes,f)!=bytes)throw std::runtime_error("BFS capture write");}
  else{std::vector<unsigned char> chunk(1<<20);const unsigned char*a=static_cast<const unsigned char*>(p);
    for(size_t pos=0;pos<bytes;){size_t n=std::min(chunk.size(),bytes-pos);
      if(std::fread(chunk.data(),1,n,f)!=n||std::memcmp(chunk.data(),a+pos,n))throw std::runtime_error("BFS actual graph/level byte mismatch");
      pos+=n;}}
}
static FILE*open(const std::string&path,bool&write){FILE*f=std::fopen(path.c_str(),"rb");write=false;
  if(!f){if(errno!=ENOENT)throw std::runtime_error("BFS capture read open");f=std::fopen(path.c_str(),"wbx");write=true;}
  if(!f)throw std::runtime_error("BFS capture create");
  return f;
}
static void close(FILE*f,bool write){bool extra=!write&&std::fgetc(f)!=EOF;int status=std::fclose(f);if(extra||status)throw std::runtime_error("BFS capture trailing data/close");}
void bfs_capture_graph(const Graph&g){
  const char*prefix=std::getenv("BFS_STATE_PREFIX");if(!prefix)return;
  bool write;FILE*f=open(std::string(prefix)+".graph",write);
  uint64_t h[5]={0x42465347524150ULL,g.nodes.size(),g.edges.size(),uint64_t(int64_t(g.file_source)),0};
  try{transfer(f,h,sizeof(h),write);transfer(f,g.nodes.data(),g.nodes.size()*sizeof(Node),write);transfer(f,g.edges.data(),g.edges.size()*4,write);}catch(...){std::fclose(f);throw;}
  close(f,write);
}
void bfs_snapshot(int level,char stop,int n,const char*mask,const char*update,const char*visited,const int*cost,const char*actor){
  const char*prefix=std::getenv("BFS_STATE_PREFIX");if(!prefix)return;
  bool write;FILE*f=open(std::string(prefix)+"."+std::to_string(level)+".state",write);
  uint64_t h[5]={0x42465353544154ULL,uint64_t(int64_t(level)),uint64_t(n),uint64_t(stop),4};
  try{transfer(f,h,sizeof(h),write);transfer(f,mask,n,write);transfer(f,update,n,write);transfer(f,visited,n,write);transfer(f,cost,size_t(n)*4,write);}catch(...){std::fclose(f);throw;}
  close(f,write);
  const char*run=std::getenv("BFS_RUN");if(!run)run="native";
  f=std::fopen((std::string(prefix)+"."+run+".events").c_str(),"a");if(!f)throw std::runtime_error("BFS capture ledger");
  int result=std::fprintf(f,"actor=%s level=%d stop=%d nodes=%d fullstatebytes=%zu %s PASS\n",actor,level,int(stop),n,size_t(n)*7,write?"WRITE":"BYTE_EXACT_COMPARE");
  int closed=std::fclose(f);if(result<0||closed)throw std::runtime_error("BFS ledger write");
}
