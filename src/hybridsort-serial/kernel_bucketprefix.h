#ifndef HYBRID_BUCKETPREFIX_KERNEL
#define HYBRID_BUCKETPREFIX_KERNEL
void bucketPrefix(unsigned* prefix,unsigned* offsets,int blocks) {
  if(!prefix||!offsets||blocks<=0||blocks>INT_MAX/BUCKET_BLOCK_MEMORY)
    throw std::invalid_argument("invalid bucket prefix buffers");
  const int size=blocks*BUCKET_BLOCK_MEMORY;
  for(int bucket=0;bucket<DIVISIONS;++bucket) {
    int sum=0;
    for(int i=bucket;i<size;i+=DIVISIONS) {
      int count=prefix[i];prefix[i]=sum;sum+=count;
    }
    offsets[bucket]=sum;
  }
}
#endif



