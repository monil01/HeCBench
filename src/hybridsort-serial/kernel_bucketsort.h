#ifndef HYBRID_BUCKETSCATTER_KERNEL
#define HYBRID_BUCKETSCATTER_KERNEL
void bucketScatter(const float* input,const int* indices,float* output,
    const unsigned* prefix,const unsigned* offsets,int n) {
  if(!input||!indices||!output||!prefix||!offsets||n<=0)
    throw std::invalid_argument("invalid bucket scatter buffers");
  const int blocks=(n-1)/(BUCKET_THREAD_N*BUCKET_BAND)+1;
  const int stride=blocks*BUCKET_THREAD_N;
  for(int group=0;group<blocks;++group) {
    unsigned shared[BUCKET_BLOCK_MEMORY];
    for(int lane=0;lane<BUCKET_THREAD_N;++lane)
      for(int i=lane;i<BUCKET_BLOCK_MEMORY;i+=BUCKET_THREAD_N)
        shared[i]=offsets[i&(DIVISIONS-1)]+prefix[group*BUCKET_BLOCK_MEMORY+i];
    for(int lane=0;lane<BUCKET_THREAD_N;++lane) {
      const int warpBase=(lane>>BUCKET_WARP_LOG_SIZE)*DIVISIONS;
      for(int i=group*BUCKET_THREAD_N+lane;i<n;i+=stride) {
        const int encoded=indices[i];
        const unsigned destination=shared[warpBase+(encoded&(DIVISIONS-1))]+
                                   (unsigned(encoded)>>LOG_DIVISIONS);
        if(destination>=unsigned(n+DIVISIONS*4))
          throw std::runtime_error("bucket scatter destination out of range");
        output[destination]=input[i];
      }
    }
  }
}
#endif


