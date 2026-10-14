#ifndef HYBRID_HISTOGRAM_KERNEL
#define HYBRID_HISTOGRAM_KERNEL
// Complete source team/warp/lane histogram and post-barrier reduction.
void histogram1024(unsigned* output,const float* input,int n,float minimum,float maximum) {
#ifdef HISTO_WG_SIZE_0
  constexpr int local=HISTO_WG_SIZE_0;
#else
  constexpr int local=96;
#endif
  static_assert(local>0 && local<=96,"source histogram has only three warp planes");
  constexpr int teams=6144/local, stride=teams*local;
  const float span=maximum-minimum;
  if(!output||!input||n<=0||!std::isfinite(minimum)||!std::isfinite(maximum)||
     !std::isfinite(span)||span<0)throw std::invalid_argument("invalid FP32 histogram domain");
  for(int group=0;group<teams;++group) {
    unsigned shared[HISTOGRAM_BLOCK_MEMORY];
    for(int lane=0;lane<local;++lane)
      for(int i=lane;i<HISTOGRAM_BLOCK_MEMORY;i+=local)shared[i]=0;
    for(int lane=0;lane<local;++lane) {
      const int warpBase=(lane>>BUCKET_WARP_LOG_SIZE)*HISTOGRAM_BIN_COUNT;
      for(int pos=group*local+lane;pos<n;pos+=stride) {
        const float value=input[pos];
        if(!std::isfinite(value)||value<minimum||value>maximum)
          throw std::invalid_argument("nonfinite/out-of-domain histogram input");
        const unsigned bin=span==0?0u:unsigned(((value-minimum)/span)*HISTOGRAM_BIN_COUNT);
        // Original maximum-endpoint wrap to bin0 is intentional.
        ++shared[warpBase+(bin&0x3ffu)];
      }
    }
    for(int lane=0;lane<local;++lane)for(int bin=lane;bin<HISTOGRAM_BIN_COUNT;bin+=local) {
      unsigned sum=0;
      for(int warp=0;warp<HISTOGRAM_BLOCK_MEMORY;warp+=HISTOGRAM_BIN_COUNT)
        sum+=shared[bin+warp]&0x07ffffffu;
      output[bin]+=sum;
    }
  }
}
#endif
