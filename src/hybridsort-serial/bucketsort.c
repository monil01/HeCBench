#include "bucketsort.h"
#include <cmath>
#include <vector>
#include <stdexcept>
#include <climits>
#include "kernel_histogram.h"
#include "kernel_bucketcount.h"
#include "kernel_bucketprefix.h"
#include "kernel_bucketsort.h"

void calcPivotPoints(float* histogram,int histosize,int n,int divisions,
    float minimum,float maximum,float* pivots,float width) {
  if(!histogram||!pivots||histosize!=HISTOGRAM_BIN_COUNT||divisions!=DIVISIONS||
     n<=0||!std::isfinite(minimum)||!std::isfinite(maximum)||maximum<minimum||
     !std::isfinite(width)||width<0)throw std::invalid_argument("invalid pivot domain");
  const float elemsPerSlice=n/(float)divisions;
  float startsAt=minimum,endsAt=minimum+width,need=elemsPerSlice;
  int index=0;
  for(int bin=0;bin<histosize;++bin) {
    if(bin==histosize-1) {
      // Source's !(index<divisions) was an out-of-bounds write. Preserve its
      // defined default behavior; define only the otherwise missing-first-pivot
      // case in this final bin, avoiding pivots[-1].
      if(index==0) {
        const float position=histogram[bin]>0?startsAt+(need/histogram[bin])*width:maximum;
        pivots[index++]=position;
      }
      break;
    }
    while(histogram[bin]>need) {
      if(index>=divisions)throw std::runtime_error("source FP32 pivot count overflow");
      pivots[index++]=startsAt+(need/histogram[bin])*width;
      startsAt+=(need/histogram[bin])*width;
      histogram[bin]-=need;need=elemsPerSlice;
    }
    need-=histogram[bin];startsAt=endsAt;endsAt+=width;
  }
  while(index<divisions) {pivots[index]=pivots[index-1];++index;}
}
void alignBuckets(const unsigned* counts,int* sizes,int* nulls,unsigned* original,unsigned* aligned) {
  if(!counts||!sizes||!nulls||!original||!aligned)
    throw std::invalid_argument("null bucket alignment buffers");
  original[0]=0;unsigned start=0;
  for(int bin=0;bin<DIVISIONS;++bin) {
    original[bin+1]=original[bin]+counts[bin];
    nulls[bin]=(counts[bin]%4)?int((counts[bin]&~3u)+4-counts[bin]):0;
    sizes[bin]=(counts[bin]+nulls[bin])/4;
    aligned[bin]=start;start+=sizes[bin]*4;
  }
}
void bucketSort(float* input,float* output,int n,int* sizes,int* nulls,
    float minimum,float maximum,unsigned* original) {
  if(!input||!output||!sizes||!nulls||!original||n<=0||
     n>INT_MAX/4-DIVISIONS*4)throw std::invalid_argument("invalid source bucket shape");
  const int blocks=(n-1)/(BUCKET_THREAD_N*BUCKET_BAND)+1;
  if(size_t(blocks)*BUCKET_BLOCK_MEMORY>INT_MAX)
    throw std::invalid_argument("source int32 bucket workspace overflow");
  std::vector<unsigned> counts(DIVISIONS,0),prefix(size_t(blocks)*BUCKET_BLOCK_MEMORY),aligned(DIVISIONS);
  std::vector<float> histogram(HISTOGRAM_BIN_COUNT),pivots(DIVISIONS);
  std::vector<int> indices(n);
  histogram1024(counts.data(),input,n,minimum,maximum);
  for(int i=0;i<HISTOGRAM_BIN_COUNT;++i)histogram[i]=float(counts[i]);
  calcPivotPoints(histogram.data(),HISTOGRAM_BIN_COUNT,n,DIVISIONS,minimum,maximum,
                  pivots.data(),(maximum-minimum)/(float)HISTOGRAM_BIN_COUNT);
  bucketCount(input,indices.data(),prefix.data(),pivots.data(),n);
  bucketPrefix(prefix.data(),counts.data(),blocks);
  alignBuckets(counts.data(),sizes,nulls,original,aligned.data());
  // Define source's uninitialized alignment holes as a value below ALL finite
  // input, so the original front-padding compaction works for signed file data.
  int padded=0;for(int i=0;i<DIVISIONS;++i)padded+=sizes[i]*4;
  for(int i=0;i<padded;++i)output[i]=-INFINITY;
  bucketScatter(input,indices.data(),output,prefix.data(),aligned.data(),n);
}
