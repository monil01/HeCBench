/*
 * Copyright 1993-2010 NVIDIA Corporation.  All rights reserved.
 *
 * Please refer to the NVIDIA end user license agreement (EULA) associated
 * with this source code for terms and conditions that govern your use of
 * this software. Any use, reproduction, disclosure, or distribution of
 * this software and related documentation outside the terms of the EULA
 * is strictly prohibited.
 *
 */

inline void ComparatorPrivate(
    unsigned int *keyA,
    unsigned int *valA,
    unsigned int *keyB,
    unsigned int *valB,
    unsigned int dir)
{
  if( (*keyA > *keyB) == dir ){
    unsigned int t;
    t = *keyA; *keyA = *keyB; *keyB = t;
    t = *valA; *valA = *valB; *valB = t;
  }
}

inline void ComparatorLocal(
    unsigned int* keyA,
    unsigned int* valA,
    unsigned int* keyB,
    unsigned int* valB,
    const unsigned int dir)
{
  if( (*keyA > *keyB) == dir ){
    unsigned int t;
    t = *keyA; *keyA = *keyB; *keyB = t;
    t = *valA; *valA = *valB; *valB = t;
  }
}


static void loadTile(unsigned* key,unsigned* val,const unsigned* srcKey,const unsigned* srcVal,
                     unsigned team,unsigned threads) {
  for (unsigned lid=0;lid<threads;++lid) {
    unsigned base=team*LOCAL_SIZE_LIMIT+lid;
    key[lid]=srcKey[base];val[lid]=srcVal[base];
    key[lid+LOCAL_SIZE_LIMIT/2]=srcKey[base+LOCAL_SIZE_LIMIT/2];
    val[lid+LOCAL_SIZE_LIMIT/2]=srcVal[base+LOCAL_SIZE_LIMIT/2];
  }
}
static void storeTile(unsigned* dstKey,unsigned* dstVal,const unsigned* key,const unsigned* val,
                      unsigned team,unsigned threads) {
  for (unsigned lid=0;lid<threads;++lid) {
    unsigned base=team*LOCAL_SIZE_LIMIT+lid;
    dstKey[base]=key[lid];dstVal[base]=val[lid];
    dstKey[base+LOCAL_SIZE_LIMIT/2]=key[lid+LOCAL_SIZE_LIMIT/2];
    dstVal[base+LOCAL_SIZE_LIMIT/2]=val[lid+LOCAL_SIZE_LIMIT/2];
  }
}
// Each stride is a complete source barrier-separated phase. Comparator pairs
// are disjoint within that phase, so direct scalar pair writes are simultaneous
// equivalents (no next phase begins until every logical lane has executed).
void bitonicSortLocal(unsigned* dstKey,unsigned* dstVal,const unsigned* srcKey,const unsigned* srcVal,
                      unsigned arrayLength,unsigned dir,unsigned teams,unsigned threads) {
  for (unsigned team=0;team<teams;++team) {
    unsigned key[LOCAL_SIZE_LIMIT],val[LOCAL_SIZE_LIMIT];
    loadTile(key,val,srcKey,srcVal,team,threads);
    for (unsigned size=2;size<arrayLength;size<<=1)
      for (unsigned stride=size/2;stride;stride>>=1)
        for (unsigned lid=0;lid<threads;++lid) {
          unsigned ddd=dir^((lid&(size/2))!=0);
          unsigned pos=2*lid-(lid&(stride-1));
          ComparatorLocal(key+pos,val+pos,key+pos+stride,val+pos+stride,ddd);
        }
    for (unsigned stride=arrayLength/2;stride;stride>>=1)
      for (unsigned lid=0;lid<threads;++lid) {
        unsigned pos=2*lid-(lid&(stride-1));
        ComparatorLocal(key+pos,val+pos,key+pos+stride,val+pos+stride,dir);
      }
    storeTile(dstKey,dstVal,key,val,team,threads);
  }
}
void bitonicSortLocal1(unsigned* dstKey,unsigned* dstVal,const unsigned* srcKey,const unsigned* srcVal,
                       unsigned teams,unsigned threads) {
  for (unsigned team=0;team<teams;++team) {
    unsigned key[LOCAL_SIZE_LIMIT],val[LOCAL_SIZE_LIMIT];
    loadTile(key,val,srcKey,srcVal,team,threads);
    for (unsigned size=2;size<LOCAL_SIZE_LIMIT;size<<=1)
      for (unsigned stride=size/2;stride;stride>>=1)
        for (unsigned lid=0;lid<threads;++lid) {
          unsigned comparatorI=(team*threads+lid)&(LOCAL_SIZE_LIMIT/2-1);
          unsigned ddd=(comparatorI&(size/2))!=0;
          unsigned pos=2*lid-(lid&(stride-1));
          ComparatorLocal(key+pos,val+pos,key+pos+stride,val+pos+stride,ddd);
        }
    for (unsigned stride=LOCAL_SIZE_LIMIT/2;stride;stride>>=1)
      for (unsigned lid=0;lid<threads;++lid) {
        unsigned pos=2*lid-(lid&(stride-1));
        ComparatorLocal(key+pos,val+pos,key+pos+stride,val+pos+stride,team&1);
      }
    storeTile(dstKey,dstVal,key,val,team,threads);
  }
}
void bitonicMergeGlobal(unsigned* dstKey,unsigned* dstVal,const unsigned* srcKey,const unsigned* srcVal,
                        unsigned arrayLength,unsigned size,unsigned stride,unsigned dir,
                        unsigned teams,unsigned threads) {
  for (unsigned team=0;team<teams;++team) for (unsigned lid=0;lid<threads;++lid) {
    unsigned globalI=team*threads+lid;
    unsigned comparatorI=globalI&(arrayLength/2-1);
    unsigned ddd=dir^((comparatorI&(size/2))!=0);
    unsigned pos=2*globalI-(globalI&(stride-1));
    unsigned a=srcKey[pos],av=srcVal[pos],b=srcKey[pos+stride],bv=srcVal[pos+stride];
    ComparatorPrivate(&a,&av,&b,&bv,ddd);
    dstKey[pos]=a;dstVal[pos]=av;dstKey[pos+stride]=b;dstVal[pos+stride]=bv;
  }
}
void bitonicMergeLocal(unsigned* dstKey,unsigned* dstVal,const unsigned* srcKey,const unsigned* srcVal,
                       unsigned arrayLength,unsigned size,unsigned stride,unsigned dir,
                       unsigned teams,unsigned threads) {
  for (unsigned team=0;team<teams;++team) {
    unsigned key[LOCAL_SIZE_LIMIT],val[LOCAL_SIZE_LIMIT];
    loadTile(key,val,srcKey,srcVal,team,threads);
    for (unsigned step=stride;step;step>>=1)
      for (unsigned lid=0;lid<threads;++lid) {
        unsigned comparatorI=(team*threads+lid)&(arrayLength/2-1);
        unsigned ddd=dir^((comparatorI&(size/2))!=0);
        unsigned pos=2*lid-(lid&(step-1));
        ComparatorLocal(key+pos,val+pos,key+pos+step,val+pos+step,ddd);
      }
    storeTile(dstKey,dstVal,key,val,team,threads);
  }
}
