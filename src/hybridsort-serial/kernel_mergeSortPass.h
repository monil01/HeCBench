#ifndef HYBRID_MERGE_PASS_KERNEL
#define HYBRID_MERGE_PASS_KERNEL
void mergeSortPass(const float4* input,float4* result,const int* starts,
    int threadsPerDiv,int nrElems,int vectors,int divisions,int globalCount,int localSize) {
  if(!input||!result||!starts||threadsPerDiv<=0||nrElems<2||nrElems%2||
     vectors<=0||divisions!=DIVISIONS||globalCount<=0||localSize<=0||globalCount%localSize)
    throw std::invalid_argument("invalid source merge-pass shape");
  for(int group=0;group<globalCount/localSize;++group)for(int lane=0;lane<localSize;++lane) {
    const int gid=group*localSize+lane,division=gid/threadsPerDiv;
    if(division>=divisions)continue;
    const int run=gid-division*threadsPerDiv;
    const int astart=starts[division]+run*nrElems,bstart=astart+nrElems/2;
    // Do not form the source's out-of-object inactive-run pointer.
    if(astart>=starts[division+1])continue;
    if(bstart>=starts[division+1]) {
      for(int i=0;i<starts[division+1]-astart;++i)
        storeVector(result,astart+i,loadVector(input,astart+i));
      continue;
    }
    int ai=0,bi=0,out=0;
    float4 a=loadVector(input,astart),b=loadVector(input,bstart);
    const float4 zero={0.f,0.f,0.f,0.f};
    while(true) {
      const float4 nextA=loadVector(input,astart+ai+1);
      const float4 nextB=bstart+bi+1>=vectors?zero:loadVector(input,bstart+bi+1);
      const float4 low=getLowest(a,b),high=getHighest(a,b);
      a=sortElem(low);b=sortElem(high);
      storeVector(result,astart+out++,a);
      const bool leftA=ai+1<nrElems/2;
      const bool leftB=bi+1<nrElems/2 && bstart+bi+1<starts[division+1];
      if(leftA) {
        if(leftB) {
          if(nextA.x<nextB.x) {++ai;a=nextA;}
          else {++bi;a=nextB;}
        } else {++ai;a=nextA;}
      } else {
        if(leftB) {++bi;a=nextB;}
        else break;
      }
    }
    storeVector(result,astart+out++,b);
  }
}
#endif
