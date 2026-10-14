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
#include <cassert>
#include "conv.h"

#define ROWS_BLOCKDIM_X 16
#define COLUMNS_BLOCKDIM_X 16
#define ROWS_BLOCKDIM_Y 4
#define COLUMNS_BLOCKDIM_Y 8
#define ROWS_RESULT_STEPS 8
#define COLUMNS_RESULT_STEPS 8
#define ROWS_HALO_STEPS 1
#define COLUMNS_HALO_STEPS 1

void convolutionRows(float* __restrict dst,const float* __restrict src,
    const float* __restrict kernel,int imageW,int imageH,int pitch) {
  assert(ROWS_BLOCKDIM_X*ROWS_HALO_STEPS>=KERNEL_RADIUS);
  assert(imageW%(ROWS_RESULT_STEPS*ROWS_BLOCKDIM_X)==0);
  assert(imageH%ROWS_BLOCKDIM_Y==0);
  const int teamX=imageW/ROWS_RESULT_STEPS/ROWS_BLOCKDIM_X;
  const int teamY=imageH/ROWS_BLOCKDIM_Y;
  for(int team=0;team<teamX*teamY;++team) {
    float l_Data[ROWS_BLOCKDIM_Y][(ROWS_RESULT_STEPS+2*ROWS_HALO_STEPS)*ROWS_BLOCKDIM_X];
    const int gidX=team%teamX,gidY=team/teamX;
    for(int lane=0;lane<ROWS_BLOCKDIM_X*ROWS_BLOCKDIM_Y;++lane) {
      int lidX=lane%ROWS_BLOCKDIM_X,lidY=lane/ROWS_BLOCKDIM_X;
      int baseX=(gidX*ROWS_RESULT_STEPS-ROWS_HALO_STEPS)*ROWS_BLOCKDIM_X+lidX;
      int baseY=gidY*ROWS_BLOCKDIM_Y+lidY;
      // Guard actual integer addresses; never form the source's negative pointer.
      for(int i=ROWS_HALO_STEPS;i<ROWS_HALO_STEPS+ROWS_RESULT_STEPS;++i)
        l_Data[lidY][lidX+i*ROWS_BLOCKDIM_X]=src[baseY*pitch+baseX+i*ROWS_BLOCKDIM_X];
      for(int i=0;i<ROWS_HALO_STEPS;++i)
        l_Data[lidY][lidX+i*ROWS_BLOCKDIM_X]=(baseX+i*ROWS_BLOCKDIM_X>=0)?src[baseY*pitch+baseX+i*ROWS_BLOCKDIM_X]:0;
      for(int i=ROWS_HALO_STEPS+ROWS_RESULT_STEPS;i<ROWS_HALO_STEPS+ROWS_RESULT_STEPS+ROWS_HALO_STEPS;++i)
        l_Data[lidY][lidX+i*ROWS_BLOCKDIM_X]=(baseX+i*ROWS_BLOCKDIM_X<imageW)?src[baseY*pitch+baseX+i*ROWS_BLOCKDIM_X]:0;
    }
    // Source barrier: every main/halo load precedes every lane's computation.
    for(int lane=0;lane<ROWS_BLOCKDIM_X*ROWS_BLOCKDIM_Y;++lane) {
      int lidX=lane%ROWS_BLOCKDIM_X,lidY=lane/ROWS_BLOCKDIM_X;
      int baseX=(gidX*ROWS_RESULT_STEPS-ROWS_HALO_STEPS)*ROWS_BLOCKDIM_X+lidX;
      int baseY=gidY*ROWS_BLOCKDIM_Y+lidY;
      for(int i=ROWS_HALO_STEPS;i<ROWS_HALO_STEPS+ROWS_RESULT_STEPS;++i) {
        float sum=0;
        for(int j=-KERNEL_RADIUS;j<=KERNEL_RADIUS;++j)
          sum+=kernel[KERNEL_RADIUS-j]*l_Data[lidY][lidX+i*ROWS_BLOCKDIM_X+j];
        dst[baseY*pitch+baseX+i*ROWS_BLOCKDIM_X]=sum;
      }
    }
  }
}
void convolutionColumns(float* __restrict dst,const float* __restrict src,
    const float* __restrict kernel,int imageW,int imageH,int pitch) {
  assert(COLUMNS_BLOCKDIM_Y*COLUMNS_HALO_STEPS>=KERNEL_RADIUS);
  assert(imageW%COLUMNS_BLOCKDIM_X==0);
  assert(imageH%(COLUMNS_RESULT_STEPS*COLUMNS_BLOCKDIM_Y)==0);
  const int teamX=imageW/COLUMNS_BLOCKDIM_X;
  const int teamY=imageH/COLUMNS_RESULT_STEPS/COLUMNS_BLOCKDIM_Y;
  for(int team=0;team<teamX*teamY;++team) {
    float l_Data[COLUMNS_BLOCKDIM_X][(COLUMNS_RESULT_STEPS+2*COLUMNS_HALO_STEPS)*COLUMNS_BLOCKDIM_Y+1];
    const int gidX=team%teamX,gidY=team/teamX;
    for(int lane=0;lane<COLUMNS_BLOCKDIM_X*COLUMNS_BLOCKDIM_Y;++lane) {
      int lidX=lane%COLUMNS_BLOCKDIM_X,lidY=lane/COLUMNS_BLOCKDIM_X;
      int baseX=gidX*COLUMNS_BLOCKDIM_X+lidX;
      int baseY=(gidY*COLUMNS_RESULT_STEPS-COLUMNS_HALO_STEPS)*COLUMNS_BLOCKDIM_Y+lidY;
      for(int i=COLUMNS_HALO_STEPS;i<COLUMNS_HALO_STEPS+COLUMNS_RESULT_STEPS;++i)
        l_Data[lidX][lidY+i*COLUMNS_BLOCKDIM_Y]=src[(baseY+i*COLUMNS_BLOCKDIM_Y)*pitch+baseX];
      for(int i=0;i<COLUMNS_HALO_STEPS;++i)
        l_Data[lidX][lidY+i*COLUMNS_BLOCKDIM_Y]=(baseY+i*COLUMNS_BLOCKDIM_Y>=0)?src[(baseY+i*COLUMNS_BLOCKDIM_Y)*pitch+baseX]:0;
      for(int i=COLUMNS_HALO_STEPS+COLUMNS_RESULT_STEPS;i<COLUMNS_HALO_STEPS+COLUMNS_RESULT_STEPS+COLUMNS_HALO_STEPS;++i)
        l_Data[lidX][lidY+i*COLUMNS_BLOCKDIM_Y]=(baseY+i*COLUMNS_BLOCKDIM_Y<imageH)?src[(baseY+i*COLUMNS_BLOCKDIM_Y)*pitch+baseX]:0;
    }
    // Source barrier; keep original +1 shared-column padding and all lane work.
    for(int lane=0;lane<COLUMNS_BLOCKDIM_X*COLUMNS_BLOCKDIM_Y;++lane) {
      int lidX=lane%COLUMNS_BLOCKDIM_X,lidY=lane/COLUMNS_BLOCKDIM_X;
      int baseX=gidX*COLUMNS_BLOCKDIM_X+lidX;
      int baseY=(gidY*COLUMNS_RESULT_STEPS-COLUMNS_HALO_STEPS)*COLUMNS_BLOCKDIM_Y+lidY;
      for(int i=COLUMNS_HALO_STEPS;i<COLUMNS_HALO_STEPS+COLUMNS_RESULT_STEPS;++i) {
        float sum=0;
        for(int j=-KERNEL_RADIUS;j<=KERNEL_RADIUS;++j)
          sum+=kernel[KERNEL_RADIUS-j]*l_Data[lidX][lidY+i*COLUMNS_BLOCKDIM_Y+j];
        dst[(baseY+i*COLUMNS_BLOCKDIM_Y)*pitch+baseX]=sum;
      }
    }
  }
}
