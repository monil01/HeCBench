#include "mergesort.h"
#include <cmath>
#include <cstring>
#include <vector>
#include <stdexcept>
#include <climits>
#include <cstdio>
#include <cstdint>

float4 loadVector(const float4* list,int index) {
  float4 value;
  std::memcpy(&value,reinterpret_cast<const unsigned char*>(list)+size_t(index)*sizeof(float4),sizeof(value));
  return value;
}
void storeVector(float4* list,int index,float4 value) {
  std::memcpy(reinterpret_cast<unsigned char*>(list)+size_t(index)*sizeof(float4),&value,sizeof(value));
}
float4 sortElem(float4 r) {
  const float x=r.x,y=r.y,z=r.z,w=r.w;
  const bool xy=x>y,zw=z>w;
  const float xmin=xy?y:x,xmax=xy?x:y,zmin=zw?w:z,zmax=zw?z:w;
  const bool lo=xmin>zmin,hi=xmax>zmax;
  const float first=lo?zmin:xmin,middle1=hi?zmax:xmax;
  const float middle2=lo?xmin:zmin,last=hi?xmax:zmax;
  const bool middle=middle1>middle2;
  // Complementary compare-exchanges preserve signed-zero multiplicities;
  // source numeric comparisons/network are otherwise identical.
  return {first,middle?middle2:middle1,middle?middle1:middle2,last};
}
float4 getLowest(float4 a,float4 b) {
  return {a.x<b.w?a.x:b.w,a.y<b.z?a.y:b.z,a.z<b.y?a.z:b.y,a.w<b.x?a.w:b.x};
}
float4 getHighest(float4 a,float4 b) {
  return {a.w>=b.x?a.w:b.x,a.z>=b.y?a.z:b.y,a.y>=b.z?a.y:b.z,a.x>=b.w?a.x:b.w};
}
#include "kernel_mergeSortPass.h"

void mergePack(float4* destination,const float4* source,const int* starts,
    const int* nulls,const unsigned* original,int divisions,int largest) {
  float* output=reinterpret_cast<float*>(destination);
  const float* input=reinterpret_cast<const float*>(source);
  for(int division=0;division<divisions;++division)
    for(int i=0;i<largest;++i)
      if(original[division]+i<original[division+1])
        output[original[division]+i]=input[starts[division]*4+nulls[division]+i];
}
float4* runMergeSort(int n,int divisions,float4* originalList,float4* resultList,
    int* sizes,int* nulls,unsigned* original) {
  if(!originalList||!resultList||!sizes||!nulls||!original||n<=0||n%4||divisions!=DIVISIONS)
    throw std::invalid_argument("invalid source merge buffers/shape");
  std::vector<int> starts(divisions+1,0);
  int largest=-1;
  for(int i=1;i<=divisions;++i) {
    if(sizes[i-1]<0||nulls[i-1]<0||nulls[i-1]>3||
       uint64_t(sizes[i-1])*4<unsigned(nulls[i-1])||
       original[i]<original[i-1]||
       uint64_t(sizes[i-1])*4-nulls[i-1]!=original[i]-original[i-1])
      throw std::invalid_argument("invalid merge bucket descriptors");
    starts[i]=starts[i-1]+sizes[i-1];largest=std::max(largest,sizes[i-1]);
  }
  if(starts[divisions]!=n/4)throw std::invalid_argument("merge size/count mismatch");
  largest*=4;
#ifdef MERGE_WG_SIZE_0
  constexpr int threads=MERGE_WG_SIZE_0;
#else
  constexpr int threads=256;
#endif
  static_assert(threads>0,"source merge initial workgroup must be positive");
  const int blocks=(n/4+threads-1)/threads;
  for(int group=0;group<blocks;++group)for(int lane=0;lane<threads;++lane) {
    int index=group*threads+lane;
    if(index<n/4)storeVector(resultList,index,sortElem(loadVector(originalList,index)));
  }
#ifdef DEBUG
  printf("mergesort 1 \n");
  for(int i=0;i<n/4;++i) {const float4 v=loadVector(resultList,i);printf("%f %f %f %f\n",v.x,v.y,v.z,v.w);}
#endif
  int nrElems=2;
  while(true) {
    const int floatsPerThread=nrElems*4;
    const int perDivision=int(std::ceil(largest/(float)floatsPerThread));
    if(perDivision<=0||int64_t(perDivision)*divisions>INT_MAX)
      throw std::invalid_argument("source int32 logical merge grid overflow");
    const int needed=perDivision*divisions;
#ifdef MERGE_WG_SIZE_1
    int local=MERGE_WG_SIZE_1;
#else
    int local=208;
#endif
    if(local<=0)throw std::invalid_argument("invalid source merge workgroup");
    int grid=needed/local+(needed%local!=0);
    if(grid<8) {grid=8;local=needed/grid+(needed%grid!=0);}
    if(int64_t(grid)*local>INT_MAX)throw std::invalid_argument("source padded merge grid overflow");
    float4* temp=originalList;originalList=resultList;resultList=temp;
    mergeSortPass(originalList,resultList,starts.data(),perDivision,nrElems,n/4,divisions,grid*local,local);
    nrElems*=2;
    if(perDivision==1)break;
  }
#ifdef DEBUG
  printf("mergesort 2 \n");
  for(int i=0;i<n/4;++i) {const float4 v=loadVector(resultList,i);printf("%f %f %f %f\n",v.x,v.y,v.z,v.w);}
#endif
  mergePack(originalList,resultList,starts.data(),nulls,original,divisions,largest);
  return originalList;
}
