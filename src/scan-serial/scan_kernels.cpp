// Plain scalar lowering of original scan OMP/CUDA Blelloch kernels.
#include "scan_kernels.h"
#include <cstdio>
#include <cstdint>
#include <cstring>

void scanBlocks(const char*in,char*out,int64_t num_blocks,int N,bool padded) {
  for(int64_t bid=0;bid<num_blocks;++bid){
    // Fixed maximum stack capacity; only the original N (or padded indices)
    // are loaded or read. No extra cells are initialized or computed.
    char temp[4096];
    const char*t_in=in+bid*N;char*t_out=out+bid*N;
    if(!padded){
      for(int thid=0;thid<N/2;++thid){temp[2*thid]=t_in[2*thid];temp[2*thid+1]=t_in[2*thid+1];}
      int offset=1;
      for(int d=N>>1;d>0;d>>=1){
        for(int thid=0;thid<d;++thid){int ai=offset*(2*thid+1)-1,bi=offset*(2*thid+2)-1;temp[bi]+=temp[ai];}
        offset*=2;
      }
      temp[N-1]=0;
      for(int d=1;d<N;d*=2){offset>>=1;
        for(int thid=0;thid<d;++thid){int ai=offset*(2*thid+1)-1,bi=offset*(2*thid+2)-1;char value=temp[ai];temp[ai]=temp[bi];temp[bi]+=value;}
      }
      for(int thid=0;thid<N/2;++thid){t_out[2*thid]=temp[2*thid];t_out[2*thid+1]=temp[2*thid+1];}
    }else{
      for(int thid=0;thid<N/2;++thid){int a=thid,b=a+N/2;temp[a+(a>>5)]=t_in[a];temp[b+(b>>5)]=t_in[b];}
      int offset=1;
      for(int d=N>>1;d>0;d>>=1){
        for(int thid=0;thid<d;++thid){int ai=offset*(2*thid+1)-1,bi=offset*(2*thid+2)-1;ai+=ai>>5;bi+=bi>>5;temp[bi]+=temp[ai];}
        offset*=2;
      }
      temp[N-1+((N-1)>>5)]=0;
      for(int d=1;d<N;d*=2){offset>>=1;
        for(int thid=0;thid<d;++thid){int ai=offset*(2*thid+1)-1,bi=offset*(2*thid+2)-1;ai+=ai>>5;bi+=bi>>5;char value=temp[ai];temp[ai]=temp[bi];temp[bi]+=value;}
      }
      for(int thid=0;thid<N/2;++thid){int a=thid,b=a+N/2;t_out[a]=temp[a+(a>>5)];t_out[b]=temp[b+(b>>5)];}
    }
  }
}
// Optional post-timing validation, never generates production output.
bool scanAudit(const char*in,const char*out,const char*gold,int64_t blocks,int N,int repeat,bool timing,bool padded){
  uint64_t checks=0;
  for(int64_t block=0;block<blocks;++block){
    int64_t mathematical_sum=0;
    for(int i=0;i<N;++i){int64_t index=block*N+i;
      if(static_cast<unsigned char>(out[index])!=static_cast<unsigned char>(mathematical_sum)||out[index]!=gold[index])return false;
      mathematical_sum+=in[index];++checks;
    }
  }
  fprintf(stderr,"AUDIT sizeof=%zu N=%d repeat=%d timing=%d padded=%d actual=%llu exact_source_and_math\n",sizeof(char),N,repeat,timing,padded,(unsigned long long)checks);
  return true;
}

void scanBlocks(const short*in,short*out,int64_t num_blocks,int N,bool padded) {
  for(int64_t bid=0;bid<num_blocks;++bid){
    // Fixed maximum stack capacity; only the original N (or padded indices)
    // are loaded or read. No extra cells are initialized or computed.
    short temp[4096];
    const short*t_in=in+bid*N;short*t_out=out+bid*N;
    if(!padded){
      for(int thid=0;thid<N/2;++thid){temp[2*thid]=t_in[2*thid];temp[2*thid+1]=t_in[2*thid+1];}
      int offset=1;
      for(int d=N>>1;d>0;d>>=1){
        for(int thid=0;thid<d;++thid){int ai=offset*(2*thid+1)-1,bi=offset*(2*thid+2)-1;temp[bi]+=temp[ai];}
        offset*=2;
      }
      temp[N-1]=0;
      for(int d=1;d<N;d*=2){offset>>=1;
        for(int thid=0;thid<d;++thid){int ai=offset*(2*thid+1)-1,bi=offset*(2*thid+2)-1;short value=temp[ai];temp[ai]=temp[bi];temp[bi]+=value;}
      }
      for(int thid=0;thid<N/2;++thid){t_out[2*thid]=temp[2*thid];t_out[2*thid+1]=temp[2*thid+1];}
    }else{
      for(int thid=0;thid<N/2;++thid){int a=thid,b=a+N/2;temp[a+(a>>5)]=t_in[a];temp[b+(b>>5)]=t_in[b];}
      int offset=1;
      for(int d=N>>1;d>0;d>>=1){
        for(int thid=0;thid<d;++thid){int ai=offset*(2*thid+1)-1,bi=offset*(2*thid+2)-1;ai+=ai>>5;bi+=bi>>5;temp[bi]+=temp[ai];}
        offset*=2;
      }
      temp[N-1+((N-1)>>5)]=0;
      for(int d=1;d<N;d*=2){offset>>=1;
        for(int thid=0;thid<d;++thid){int ai=offset*(2*thid+1)-1,bi=offset*(2*thid+2)-1;ai+=ai>>5;bi+=bi>>5;short value=temp[ai];temp[ai]=temp[bi];temp[bi]+=value;}
      }
      for(int thid=0;thid<N/2;++thid){int a=thid,b=a+N/2;t_out[a]=temp[a+(a>>5)];t_out[b]=temp[b+(b>>5)];}
    }
  }
}
// Optional post-timing validation, never generates production output.
bool scanAudit(const short*in,const short*out,const short*gold,int64_t blocks,int N,int repeat,bool timing,bool padded){
  uint64_t checks=0;
  for(int64_t block=0;block<blocks;++block){
    int64_t mathematical_sum=0;
    for(int i=0;i<N;++i){int64_t index=block*N+i;
      if(static_cast<unsigned short>(out[index])!=static_cast<unsigned short>(mathematical_sum)||out[index]!=gold[index])return false;
      mathematical_sum+=in[index];++checks;
    }
  }
  fprintf(stderr,"AUDIT sizeof=%zu N=%d repeat=%d timing=%d padded=%d actual=%llu exact_source_and_math\n",sizeof(short),N,repeat,timing,padded,(unsigned long long)checks);
  return true;
}

void scanBlocks(const int*in,int*out,int64_t num_blocks,int N,bool padded) {
  for(int64_t bid=0;bid<num_blocks;++bid){
    // Fixed maximum stack capacity; only the original N (or padded indices)
    // are loaded or read. No extra cells are initialized or computed.
    int temp[4096];
    const int*t_in=in+bid*N;int*t_out=out+bid*N;
    if(!padded){
      for(int thid=0;thid<N/2;++thid){temp[2*thid]=t_in[2*thid];temp[2*thid+1]=t_in[2*thid+1];}
      int offset=1;
      for(int d=N>>1;d>0;d>>=1){
        for(int thid=0;thid<d;++thid){int ai=offset*(2*thid+1)-1,bi=offset*(2*thid+2)-1;temp[bi]+=temp[ai];}
        offset*=2;
      }
      temp[N-1]=0;
      for(int d=1;d<N;d*=2){offset>>=1;
        for(int thid=0;thid<d;++thid){int ai=offset*(2*thid+1)-1,bi=offset*(2*thid+2)-1;int value=temp[ai];temp[ai]=temp[bi];temp[bi]+=value;}
      }
      for(int thid=0;thid<N/2;++thid){t_out[2*thid]=temp[2*thid];t_out[2*thid+1]=temp[2*thid+1];}
    }else{
      for(int thid=0;thid<N/2;++thid){int a=thid,b=a+N/2;temp[a+(a>>5)]=t_in[a];temp[b+(b>>5)]=t_in[b];}
      int offset=1;
      for(int d=N>>1;d>0;d>>=1){
        for(int thid=0;thid<d;++thid){int ai=offset*(2*thid+1)-1,bi=offset*(2*thid+2)-1;ai+=ai>>5;bi+=bi>>5;temp[bi]+=temp[ai];}
        offset*=2;
      }
      temp[N-1+((N-1)>>5)]=0;
      for(int d=1;d<N;d*=2){offset>>=1;
        for(int thid=0;thid<d;++thid){int ai=offset*(2*thid+1)-1,bi=offset*(2*thid+2)-1;ai+=ai>>5;bi+=bi>>5;int value=temp[ai];temp[ai]=temp[bi];temp[bi]+=value;}
      }
      for(int thid=0;thid<N/2;++thid){int a=thid,b=a+N/2;t_out[a]=temp[a+(a>>5)];t_out[b]=temp[b+(b>>5)];}
    }
  }
}
// Optional post-timing validation, never generates production output.
bool scanAudit(const int*in,const int*out,const int*gold,int64_t blocks,int N,int repeat,bool timing,bool padded){
  uint64_t checks=0;
  for(int64_t block=0;block<blocks;++block){
    int64_t mathematical_sum=0;
    for(int i=0;i<N;++i){int64_t index=block*N+i;
      if(static_cast<unsigned int>(out[index])!=static_cast<unsigned int>(mathematical_sum)||out[index]!=gold[index])return false;
      mathematical_sum+=in[index];++checks;
    }
  }
  fprintf(stderr,"AUDIT sizeof=%zu N=%d repeat=%d timing=%d padded=%d actual=%llu exact_source_and_math\n",sizeof(int),N,repeat,timing,padded,(unsigned long long)checks);
  return true;
}

void scanBlocks(const long*in,long*out,int64_t num_blocks,int N,bool padded) {
  for(int64_t bid=0;bid<num_blocks;++bid){
    // Fixed maximum stack capacity; only the original N (or padded indices)
    // are loaded or read. No extra cells are initialized or computed.
    long temp[4096];
    const long*t_in=in+bid*N;long*t_out=out+bid*N;
    if(!padded){
      for(int thid=0;thid<N/2;++thid){temp[2*thid]=t_in[2*thid];temp[2*thid+1]=t_in[2*thid+1];}
      int offset=1;
      for(int d=N>>1;d>0;d>>=1){
        for(int thid=0;thid<d;++thid){int ai=offset*(2*thid+1)-1,bi=offset*(2*thid+2)-1;temp[bi]+=temp[ai];}
        offset*=2;
      }
      temp[N-1]=0;
      for(int d=1;d<N;d*=2){offset>>=1;
        for(int thid=0;thid<d;++thid){int ai=offset*(2*thid+1)-1,bi=offset*(2*thid+2)-1;long value=temp[ai];temp[ai]=temp[bi];temp[bi]+=value;}
      }
      for(int thid=0;thid<N/2;++thid){t_out[2*thid]=temp[2*thid];t_out[2*thid+1]=temp[2*thid+1];}
    }else{
      for(int thid=0;thid<N/2;++thid){int a=thid,b=a+N/2;temp[a+(a>>5)]=t_in[a];temp[b+(b>>5)]=t_in[b];}
      int offset=1;
      for(int d=N>>1;d>0;d>>=1){
        for(int thid=0;thid<d;++thid){int ai=offset*(2*thid+1)-1,bi=offset*(2*thid+2)-1;ai+=ai>>5;bi+=bi>>5;temp[bi]+=temp[ai];}
        offset*=2;
      }
      temp[N-1+((N-1)>>5)]=0;
      for(int d=1;d<N;d*=2){offset>>=1;
        for(int thid=0;thid<d;++thid){int ai=offset*(2*thid+1)-1,bi=offset*(2*thid+2)-1;ai+=ai>>5;bi+=bi>>5;long value=temp[ai];temp[ai]=temp[bi];temp[bi]+=value;}
      }
      for(int thid=0;thid<N/2;++thid){int a=thid,b=a+N/2;t_out[a]=temp[a+(a>>5)];t_out[b]=temp[b+(b>>5)];}
    }
  }
}
// Optional post-timing validation, never generates production output.
bool scanAudit(const long*in,const long*out,const long*gold,int64_t blocks,int N,int repeat,bool timing,bool padded){
  uint64_t checks=0;
  for(int64_t block=0;block<blocks;++block){
    int64_t mathematical_sum=0;
    for(int i=0;i<N;++i){int64_t index=block*N+i;
      if(static_cast<unsigned long>(out[index])!=static_cast<unsigned long>(mathematical_sum)||out[index]!=gold[index])return false;
      mathematical_sum+=in[index];++checks;
    }
  }
  fprintf(stderr,"AUDIT sizeof=%zu N=%d repeat=%d timing=%d padded=%d actual=%llu exact_source_and_math\n",sizeof(long),N,repeat,timing,padded,(unsigned long long)checks);
  return true;
}
