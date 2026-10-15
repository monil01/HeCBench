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

#include <iostream>
#include <algorithm>
#include <cstring>
#include <cmath>
#include <chrono>
#include "FDTD3dGPU.h"
#include "shrUtils.h"

// Source invalid tail-lane reads can extend beyond the allocation. Their
// values cannot contribute to valid output neighborhoods; define only these.
static float safeLoad(const float*buffer,int index,int padding,size_t total){
  return index>=padding&&size_t(index)<total?buffer[index]:0.0f;
}

bool fdtdGPU(float *output, float *input, const float *coeff, 
             const int dimx, const int dimy, const int dimz, const int radius, 
             const int timesteps, const int argc, const char **argv)
{
    bool ok = true;
    if(!output||!input||!coeff||dimx<1||dimy<1||dimz<1||dimx>k_dim_max||dimy>k_dim_max||dimz>k_dim_max||radius!=k_radius_default||timesteps<1)return false;

    const int         outerDimx  = dimx + 2 * radius;
    const int         outerDimy  = dimy + 2 * radius;
    const int         outerDimz  = dimz + 2 * radius;
    const size_t      volumeSize = outerDimx * outerDimy * outerDimz;
    size_t            teamSize[2];
    size_t            threadSize[2];

    // Ensure that the inner data starts on a 128B boundary
    const int padding = (128 / sizeof(float)) - radius;
    const size_t paddedVolumeSize = volumeSize + padding;

    float* bufferOut = (float*) malloc (paddedVolumeSize * sizeof(float));
    float* bufferIn = (float*) malloc (paddedVolumeSize * sizeof(float));

    if(!bufferIn||!bufferOut){free(bufferIn);free(bufferOut);return false;}
    memcpy(bufferIn + padding, input, volumeSize * sizeof(float));
    memcpy(bufferOut + padding, input, volumeSize * sizeof(float)); 

    // Get the maximum work group size
    size_t userWorkSize = 256;

    // Set the work group size
    threadSize[0] = k_localWorkX;
    threadSize[1] = userWorkSize / k_localWorkX;
    teamSize[0] = (unsigned int)ceil((float)dimx / threadSize[0]);
    teamSize[1] = (unsigned int)ceil((float)dimy / threadSize[1]);

    int teamX = teamSize[0];
    int teamY = teamSize[1];
    int numTeam = teamX * teamY;

    shrLog(" set thread size to %dx%d\n", int(threadSize[0]), int(threadSize[1]));
    shrLog(" set team size to %dx%d\n", int(teamSize[0]), int(teamSize[1]));

    // Execute the FDTD
    shrLog(" GPU FDTD loop\n");

    {
    auto start = std::chrono::steady_clock::now();

    for (int it = 0 ; it < timesteps ; it++)
    {
      for(int group=0;group<numTeam;++group){
        float tile[localWorkMaxY+2*k_radius_default][localWorkMaxX+2*k_radius_default];
        float infront[256][k_radius_default],behind[256][k_radius_default],current[256];
        int inputIndex[256],outputIndex[256];bool valid[256];
        const int workx=k_localWorkX,worky=userWorkSize/k_localWorkX;
        const int stride_y=dimx+2*k_radius_default,stride_z=stride_y*(dimy+2*k_radius_default);
        for(int lane=0;lane<256;++lane){
          const int ltidx=lane%workx,ltidy=lane/workx;
          const int gtidx=(group%teamX)*workx+ltidx,gtidy=(group/teamX)*worky+ltidy;
          valid[lane]=gtidx<dimx&&gtidy<dimy;
          inputIndex[lane]=k_radius_default*stride_y+k_radius_default+padding+gtidy*stride_y+gtidx;
          for(int i=k_radius_default-2;i>=0;--i){behind[lane][i]=safeLoad(bufferIn,inputIndex[lane],padding,paddedVolumeSize);inputIndex[lane]+=stride_z;}
          current[lane]=safeLoad(bufferIn,inputIndex[lane],padding,paddedVolumeSize);
          outputIndex[lane]=inputIndex[lane];inputIndex[lane]+=stride_z;
          for(int i=0;i<k_radius_default;++i){infront[lane][i]=safeLoad(bufferIn,inputIndex[lane],padding,paddedVolumeSize);inputIndex[lane]+=stride_z;}
        }
        for(int iz=0;iz<dimz;++iz){
          // All lane-private rolling z windows advance before the source barrier.
          for(int lane=0;lane<256;++lane){
            for(int i=k_radius_default-1;i>0;--i)behind[lane][i]=behind[lane][i-1];
            behind[lane][0]=current[lane];current[lane]=infront[lane][0];
            for(int i=0;i<k_radius_default-1;++i)infront[lane][i]=infront[lane][i+1];
            infront[lane][k_radius_default-1]=safeLoad(bufferIn,inputIndex[lane],padding,paddedVolumeSize);
            inputIndex[lane]+=stride_z;outputIndex[lane]+=stride_z;
          }
          // Complete all shared center/side halo loads before any stencil reader.
          for(int lane=0;lane<256;++lane){
            int ltidx=lane%workx,ltidy=lane/workx,tx=ltidx+k_radius_default,ty=ltidy+k_radius_default;
            int index=outputIndex[lane];
            if(ltidy<k_radius_default){
              tile[ltidy][tx]=safeLoad(bufferIn,index-k_radius_default*stride_y,padding,paddedVolumeSize);
              tile[ltidy+worky+k_radius_default][tx]=safeLoad(bufferIn,index+worky*stride_y,padding,paddedVolumeSize);
            }
            if(ltidx<k_radius_default){
              tile[ty][ltidx]=safeLoad(bufferIn,index-k_radius_default,padding,paddedVolumeSize);
              tile[ty][ltidx+workx+k_radius_default]=safeLoad(bufferIn,index+workx,padding,paddedVolumeSize);
            }
            tile[ty][tx]=current[lane];
          }
          for(int lane=0;lane<256;++lane){
            int tx=lane%workx+k_radius_default,ty=lane/workx+k_radius_default;
            float value=coeff[0]*current[lane];
            for(int i=1;i<=k_radius_default;++i){
              value+=coeff[i]*(infront[lane][i-1]+behind[lane][i-1]+tile[ty-i][tx]+
                    tile[ty+i][tx]+tile[ty][tx-i]+tile[ty][tx+i]);
            }
            if(valid[lane])bufferOut[outputIndex[lane]]=value;
          }
        }
      }

      // Toggle the buffers
      float* tmp = bufferIn;
      bufferIn = bufferOut;
      bufferOut = tmp;
    }

    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    printf("Average kernel execution time %f (s)\n", (time * 1e-9f) / timesteps);

    }

    memcpy(output, bufferIn+padding, volumeSize*sizeof(float));
    free(bufferIn);
    free(bufferOut);
    return ok;
}
