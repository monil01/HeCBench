/***************************************************************************
 * (C) Copyright 2007 The Board of Trustees of the University of Illinois.
 * All Rights Reserved. See LICENSE. Derived from the original OMP/CUDA PNS.
 ***************************************************************************/
#ifndef PNS_KERNEL_INCLUDED
#define PNS_KERNEL_INCLUDED
// Parent-only inclusion: randomc.h and rand_gen.cpp precede this file.
#include "petri.h"
#include <cstdint>
#include <cstring>
#include <vector>

#define BLOCK_SIZE 256
#define BLOCK_SIZE_BITS 8

struct TransitionLane {
  int above, left, below, right, other, mark1, mark2;
  bool enabled;
};

// Explicit signed-byte interpretation, including the original modulo-256 store.
static int place_mark(const unsigned char* places, int p) {
  return places[p] < 128 ? int(places[p]) : int(places[p])-256;
}

void fire_transition(unsigned char* places, int* conflict, const int* selected,
                     int step, int n, int active) {
  TransitionLane lanes[BLOCK_SIZE];
  // All reads/enabled stamps precede the first source barrier.
  for(int lane=0; lane<active; ++lane) {
    TransitionLane& a=lanes[lane];
    int tr=selected[lane]/n, tc=selected[lane]%n;
    int up=tr==0?2*n-1:tr-1;
    int col=(tr&1)?(tc==n-1?0:tc+1):tc;
    int down=tr==2*n-1?0:tr+1;
    a.above=up*n+col; a.left=tr*n+tc;
    a.below=down*n+col; a.right=tr*n+(tc==n-1?0:tc+1);
    a.other=down*n+(col==0?n-1:col-1);
    a.mark1=place_mark(places,a.above); a.mark2=place_mark(places,a.left);
    a.enabled=a.mark1>0 && a.mark2>0;
    if(a.enabled)conflict[a.left]=step;
  }
  // Conflict decisions read the complete enabled set. Decrements use the saved
  // marks, NOT repeated subtraction for duplicate proposals (source semantics).
  for(int lane=0; lane<active; ++lane) {
    TransitionLane& a=lanes[lane];
    int row=selected[lane]/n;
    if(a.enabled) a.enabled=((step&1)==(row&1)) ||
      (conflict[a.above]!=step && conflict[a.other]!=step);
    if(a.enabled) {
      places[a.above]=static_cast<unsigned char>(a.mark1-1);
      places[a.left]=static_cast<unsigned char>(a.mark2-1);
    }
  }
  // Second source barrier: all snapshot writes precede all increments.
  // Canonical scalar order is ascending lane. Duplicate destination increments
  // are serialized, one valid memory-operation order of the source's data race.
  for(int lane=0; lane<active; ++lane) if(lanes[lane].enabled) {
    ++places[lanes[lane].below]; ++places[lanes[lane].right];
  }
  // Third source barrier ends this group, including all inactive logical lanes.
}

void initialize_grid(uint32* mt, unsigned char* places, int* conflict,
                     int count, uint32 seed) {
  int loops=count>>(BLOCK_SIZE_BITS+2);
  for(int lane=0;lane<BLOCK_SIZE;++lane) {
    for(int i=0;i<loops;++i)
      std::memset(places+4*(lane+(i<<BLOCK_SIZE_BITS)),1,4);
    if(lane<(count>>2)-(loops<<BLOCK_SIZE_BITS))
      std::memset(places+4*(lane+(loops<<BLOCK_SIZE_BITS)),1,4);
  }
  // The source does NOT clear conflict stamps here: each logical team's stamps
  // persist when its workspace is reused by a later launch/batch.
  (void)conflict;
  RandomInit(mt,seed);
}

void run_trajectory(uint32* mt, unsigned char* places, int* conflict,
                    int n, int max_steps) {
  int count=2*n*n;
  int selected[BLOCK_SIZE];
  for(int step=0;step<max_steps;step+=MERS_N>>1) {
    BRandom(mt);
    for(int lane=0;lane<BLOCK_SIZE;++lane)selected[lane]=mt[lane]%count;
    fire_transition(places,conflict,selected,step+7,n,256);
    for(int lane=0;lane<BLOCK_SIZE;++lane)selected[lane]=mt[lane+256]%count;
    fire_transition(places,conflict,selected,step+11,n,256);
    for(int lane=0;lane<112;++lane)selected[lane]=mt[lane+512]%count;
    fire_transition(places,conflict,selected,step+13,n,112);
  }
}

void compute_reward_stat(const unsigned char* places,int count,float& variance,
                         int& maximum) {
  float sums[BLOCK_SIZE]={};
  int maxs[BLOCK_SIZE]={};
  int loops=count>>(BLOCK_SIZE_BITS+2);
  for(int lane=0;lane<BLOCK_SIZE;++lane) {
    for(int i=0;i<loops;++i) {
      int p=4*(lane+(i<<BLOCK_SIZE_BITS));
      for(int byte=0;byte<4;++byte) {
        int temp=places[p+byte];
        sums[lane]+=temp*temp;
        if(maxs[lane]<temp)maxs[lane]=temp;
      }
    }
    if(lane<((count>>2)&255)) {
      int p=4*(lane+loops*BLOCK_SIZE);
      for(int byte=0;byte<4;++byte) {
        int temp=places[p+byte];
        sums[lane]+=temp*temp;
        if(maxs[lane]<temp)maxs[lane]=temp;
      }
    }
  }
  // Separate float/int arrays replace aliasing the now-dead MT storage. Every
  // source FP32 addition and each 256-lane tree barrier remains in source order.
  for(int stride=128;stride>0;stride>>=1)
    for(int lane=0;lane<stride;++lane) {
      sums[lane]+=sums[lane+stride];
      if(maxs[lane]<maxs[lane+stride])maxs[lane]=maxs[lane+stride];
    }
  variance=sums[0]/count-1;
  maximum=maxs[0];
}

void PetrinetKernel(unsigned char* places,int* conflict,float& variance,int& max,
                     int n,int steps,uint32 seed) {
  uint32 mt[MERS_N];
  initialize_grid(mt,places,conflict,2*n*n,seed);
  run_trajectory(mt,places,conflict,n,steps);
  compute_reward_stat(places,2*n*n,variance,max);
}
#endif
