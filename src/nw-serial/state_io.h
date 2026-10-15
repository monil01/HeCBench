#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <climits>

inline FILE *nwCapture(const char *name) {
  const char *dir=std::getenv("NW_CAPTURE");
  if(!dir) return nullptr;
  char path[4096];
  int n=std::snprintf(path,sizeof(path),"%s/%s",dir,name);
  if(n<0 || static_cast<size_t>(n)>=sizeof(path)) {
    std::fprintf(stderr,"Capture path too long\n"); std::exit(1);
  }
  FILE *f=std::fopen(path,"wbx");
  if(!f) { std::perror(path); std::exit(1); }
  return f;
}
inline void nwWrite(FILE *f,const void *p,size_t bytes) {
  if(f && std::fwrite(p,1,bytes,f)!=bytes) {
    std::fprintf(stderr,"Capture write failed\n"); std::exit(1);
  }
}
inline void nwClose(FILE *f) {
  if(f && std::fclose(f)!=0) { std::fprintf(stderr,"Capture close failed\n"); std::exit(1); }
}
inline void nwSaveSequences(const int *input,int stride) {
  FILE *f=nwCapture("sequences.i32");
  if(!f) return;
  for(int i=1;i<stride;++i) nwWrite(f,input+static_cast<size_t>(i)*stride,sizeof(int));
  nwWrite(f,input+1,static_cast<size_t>(stride-1)*sizeof(int));
  nwClose(f);
}
inline void nwSaveInitial(const int *input,const int *ref,int stride,int penalty,int repeat) {
  static_assert(sizeof(int)==4 && CHAR_BIT==8,"Original 32-bit int byte format required");
  FILE *f=nwCapture("initial.sparse.i32");
  if(!f) return;
  const int header[]={stride,penalty,repeat,BLOCK_SIZE};
  nwWrite(f,header,sizeof(header));
  // Exact lossless sparse encoding: prove every omitted interior cell is zero.
  // Store BOTH actual border vectors including origin; no sampling/reconstruction
  // from a presumed generator. These observations are outside kernel timing.
  for(int i=0;i<stride;++i) {
    nwWrite(f,input+static_cast<size_t>(i)*stride,sizeof(int));
    for(int j=1;j<stride;++j) if(i && input[static_cast<size_t>(i)*stride+j]!=0) {
      std::fprintf(stderr,"Initial sparse encoding found nonzero interior\n"); std::exit(1);
    }
  }
  nwWrite(f,input,static_cast<size_t>(stride)*sizeof(int)); nwClose(f);
  // Whole reference, losslessly represented as signed bytes. Validate EVERY
  // conversion before storing, including explicitly zero-defined source borders.
  f=nwCapture("reference.i8");
  signed char buffer[65536];
  size_t count=static_cast<size_t>(stride)*stride;
  for(size_t off=0;off<count;) {
    size_t n=count-off<sizeof(buffer)?count-off:sizeof(buffer);
    for(size_t k=0;k<n;++k) {
      int x=ref[off+k];
      if(x<-128 || x>127) { std::fprintf(stderr,"Reference lossless packing range error\n"); std::exit(1); }
      buffer[k]=static_cast<signed char>(x);
    }
    nwWrite(f,buffer,n); off+=n;
  }
  nwClose(f);
}
inline void nwSaveFinal(const int *input,int stride) {
  FILE *f=nwCapture("final.i32");
  nwWrite(f,input,static_cast<size_t>(stride)*stride*sizeof(int)); nwClose(f);
}
