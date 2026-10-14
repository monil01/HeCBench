#ifndef HYBRID_BUCKETCOUNT_KERNEL
#define HYBRID_BUCKETCOUNT_KERNEL
int bucketIndex(float value,const float* pivots) {
  int index=DIVISIONS/2-1,jump=DIVISIONS/4;
  float pivot=pivots[index];
  while(jump>=1) {
    index=value<pivot?index-jump:index+jump;pivot=pivots[index];jump/=2;
  }
  return value<pivot?index:index+1;
}
void bucketCount(const float* input,int* indices,unsigned* prefix,const float* pivots,int n) {
  static_assert(BUCKET_THREAD_N>0 && BUCKET_THREAD_N<=32,
    "source BUCKET_WARP_N=1 permits at most32 bucket lanes");
  if(!input||!indices||!prefix||!pivots||n<=0)throw std::invalid_argument("invalid bucket count buffers");
  const int blocks=(n-1)/(BUCKET_THREAD_N*BUCKET_BAND)+1;
  const int stride=blocks*BUCKET_THREAD_N;
  for(int group=0;group<blocks;++group) {
    unsigned shared[BUCKET_BLOCK_MEMORY];
    for(int lane=0;lane<BUCKET_THREAD_N;++lane)
      for(int i=lane;i<BUCKET_BLOCK_MEMORY;i+=BUCKET_THREAD_N)shared[i]=0;
    // Valid deterministic linearization of source atomic capture: group, lane,
    // then each lane's grid-stride stream. No artificial zero-index helper.
    for(int lane=0;lane<BUCKET_THREAD_N;++lane) {
      const int warpBase=(lane>>BUCKET_WARP_LOG_SIZE)*DIVISIONS;
      for(int i=group*BUCKET_THREAD_N+lane;i<n;i+=stride) {
        const int bin=bucketIndex(input[i],pivots);
        const unsigned rank=shared[warpBase+bin]++;
        indices[i]=int((rank<<LOG_DIVISIONS)+unsigned(bin));
      }
    }
    for(int lane=0;lane<BUCKET_THREAD_N;++lane)
      for(int i=lane;i<BUCKET_BLOCK_MEMORY;i+=BUCKET_THREAD_N)
        prefix[group*BUCKET_BLOCK_MEMORY+i]=shared[i]&0x07ffffffu;
  }
}
#endif
