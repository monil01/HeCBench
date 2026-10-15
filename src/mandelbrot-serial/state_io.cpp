// Copyright © 2019 Intel Corporation
// SPDX-License-Identifier: MIT
#include "state_io.h"
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>
static_assert(sizeof(float)==4&&sizeof(int)==4&&std::numeric_limits<float>::is_iec559,"Original FP32/int32 ABI");
bool mandelbrot_state(const MandelParallel& actual,const MandelSerial& source,int repeat){
  auto p=actual.GetParameters();std::size_t n=std::size_t(p.row_count())*p.col_count();
  bool exact=std::memcmp(actual.data(),source.data(),n*4)==0;
  std::fprintf(stderr,"MANDELBROT source_fields=2 values=%llu exact=%d production_calls=%llu warmups=1 timed_calls=%d source_calls=%llu\n",(unsigned long long)(2*n),int(exact),actual.calls(),repeat,source.calls());
  if(!exact||actual.calls()!=1ULL+(unsigned)repeat||source.calls()!=1)return false;
  const char*path=std::getenv("MANDELBROT_STATE_FILE");if(!path)return true;
  std::vector<float> coords(p.row_count()+p.col_count());std::vector<unsigned char> chunk(1<<20);
  for(int i=0;i<p.row_count();++i)coords[i]=p.ScaleRow(i);
  for(int j=0;j<p.col_count();++j)coords[p.row_count()+j]=p.ScaleCol(j);
  FILE*f=std::fopen(path,"rb");bool writing=false;
  if(!f){if(errno!=ENOENT)return false;f=std::fopen(path,"wbx");writing=true;}
  if(!f){std::perror("Mandelbrot state open");return false;}
  std::uint64_t header[8]={0x4d414e31,1,(unsigned)p.row_count(),(unsigned)p.col_count(),(unsigned)p.max_iterations(),(unsigned)repeat,actual.calls(),n};
  bool ok=true;
  if(writing)ok=std::fwrite(header,sizeof header,1,f)==1;
  else{std::uint64_t old[8];ok=std::fread(old,sizeof old,1,f)==1&&std::memcmp(old,header,sizeof header)==0;}
  const void* fields[]={actual.data(),source.data(),coords.data()};
  std::size_t sizes[]={n*4,n*4,coords.size()*4};
  for(int field=0;field<3&&ok;++field){auto bytes=sizes[field];auto ptr=static_cast<const unsigned char*>(fields[field]);
    if(writing)ok=std::fwrite(ptr,1,bytes,f)==bytes;
    else for(std::size_t at=0;at<bytes&&ok;){auto count=std::min(bytes-at,chunk.size());ok=std::fread(chunk.data(),1,count,f)==count&&std::memcmp(ptr+at,chunk.data(),count)==0;at+=count;}
  }
  if(!writing)ok=ok&&std::fgetc(f)==EOF&&!std::ferror(f);
  if(std::fclose(f))ok=false;
  std::fprintf(stderr,"MANDELBROT actual-state %s rows=%d cols=%d max_iterations=%d repeats=%d bytes=%llu ok=%d\n",writing?"WRITE":"FULL_BYTE_COMPARE",p.row_count(),p.col_count(),p.max_iterations(),repeat,(unsigned long long)(64+2*n*4+coords.size()*4),int(ok));
  return ok;
}
