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

#include "medianfilter.h"
#include <chrono>
struct uchar4 { unsigned char x,y,z,w; };
static uchar4 unpack(unsigned int p) {
  return {static_cast<unsigned char>(p),static_cast<unsigned char>(p>>8),
          static_cast<unsigned char>(p>>16),static_cast<unsigned char>(p>>24)};
}

double MedianFilterSerial(
    const unsigned int* uiInputImage,
    unsigned int* uiDest,
    const int iImageWidth,
    const int iImageHeight)
{
  size_t szGlobalWorkSize[2];         // 2D global work items (ND range) for Median kernel
  size_t szLocalWorkSize[2];          // 2D local work items (work group) for Median kernel
  const int iBlockDimX = 16;
  const int iBlockDimY = 4;
  const int iLocalPixPitch = iBlockDimX + 2;

  szLocalWorkSize[0] = iBlockDimX;
  szLocalWorkSize[1] = iBlockDimY;
  szGlobalWorkSize[0] = ((iImageWidth+15)/16)*16;
  szGlobalWorkSize[1] = ((iImageHeight+3)/4)*4;

  auto start = std::chrono::steady_clock::now();

  int iTeamX = szGlobalWorkSize[0] / szLocalWorkSize[0];
  int iTeamY = szGlobalWorkSize[1] / szLocalWorkSize[1];

  int iNumTeams = iTeamX * iTeamY;
  int iNumThreads = iBlockDimX * iBlockDimY;

  for(int team=0;team<iNumTeams;++team)
  {
    uchar4  uc4LocalData[iLocalPixPitch*(iBlockDimY+2)];
    for(int lane=0;lane<iNumThreads;++lane)
    {
     // Get parent image x and y pixel coordinates from global ID,
     // and compute offset into parent GMEM data
     int iLocalIdX = lane % iBlockDimX;
     int iLocalIdY = lane / iBlockDimX;
     int iGroupIdX = team % iTeamX;
     int iGroupIdY = team / iTeamX;
     int iBlockX = iBlockDimX;
     int iBlockY = iBlockDimY;
     int iImagePosX = iGroupIdX * iBlockX + iLocalIdX;
     int iDevYPrime = iGroupIdY * iBlockY + iLocalIdY - 1;  // Shift offset up 1 radius (1 row) for reads
     int iImageX = iImageWidth;

     int iDevGMEMOffset = iDevYPrime * iImageX + iImagePosX;

     // Compute initial offset of current pixel within work group LMEM block
     int iLocalPixOffset = iLocalIdY * iLocalPixPitch + iLocalIdX + 1;

     // Main read of GMEM data into LMEM
     if((iDevYPrime > -1) && (iDevYPrime < iImageHeight) && (iImagePosX < iImageWidth))
     {
       uc4LocalData[iLocalPixOffset] = unpack(uiInputImage[iDevGMEMOffset]);
     }
     else
     {
       uc4LocalData[iLocalPixOffset] = {0,0,0,0};
     }

     // Work items with y ID < 2 read bottom 2 rows of LMEM
     if (iLocalIdY < 2)
     {
       // Increase local offset by 1 workgroup LMEM block height
       // to read in top rows from the next block region down
       iLocalPixOffset += iBlockY * iLocalPixPitch;

       // If source offset is within the image boundaries
       if (((iDevYPrime + iBlockY) < iImageHeight) && (iImagePosX < iImageWidth))
       {
         // Read in top rows from the next block region down
         uc4LocalData[iLocalPixOffset] = unpack(uiInputImage[iDevGMEMOffset + iBlockY * iImageX]);
       }
       else
       {
         uc4LocalData[iLocalPixOffset] = {0,0,0,0};
       }
     }

     // Work items with x ID at right workgroup edge will read Left apron pixel
     if (iLocalIdX == (iBlockX - 1))
     {
       // set local offset to read data from the next region over
       iLocalPixOffset = iLocalIdY * iLocalPixPitch;

       // If source offset is within the image boundaries and not at the leftmost workgroup
       if ((iDevYPrime > -1) && (iDevYPrime < iImageHeight) && (iGroupIdX > 0))
       {
         // Read data into the LMEM apron from the GMEM at the left edge of the next block region over
         uc4LocalData[iLocalPixOffset] = unpack(uiInputImage[iDevYPrime * iImageX + iGroupIdX * iBlockX - 1]);
       }
       else
       {
         uc4LocalData[iLocalPixOffset] = {0,0,0,0};
       }

       // If in the bottom 2 rows of workgroup block
       if (iLocalIdY < 2)
       {
         // Increase local offset by 1 workgroup LMEM block height
         // to read in top rows from the next block region down
         iLocalPixOffset += iBlockY * iLocalPixPitch;

         // If source offset in the next block down isn't off the image and not at the leftmost workgroup
         if (((iDevYPrime + iBlockY) < iImageHeight) && (iGroupIdX > 0))
         {
           // read in from GMEM (reaching down 1 workgroup LMEM block height and left 1 pixel)
           uc4LocalData[iLocalPixOffset] = unpack(uiInputImage[(iDevYPrime + iBlockY) * iImageX +
		   iGroupIdX * iBlockX - 1]);
         }
         else
         {
           uc4LocalData[iLocalPixOffset] = {0,0,0,0};
         }
       }
     }
     else if (iLocalIdX == 0) // Work items with x ID at left workgroup edge will read right apron pixel
     {
       // set local offset
       iLocalPixOffset = (iLocalIdY + 1) * iLocalPixPitch - 1;

       if ((iDevYPrime > -1) && (iDevYPrime < iImageHeight) &&
           ((iGroupIdX + 1) * iBlockX < iImageWidth))
       {
         // read in from GMEM (reaching left 1 pixel) if source offset is within image boundaries
         uc4LocalData[iLocalPixOffset] = unpack(uiInputImage[iDevYPrime * iImageX + (iGroupIdX + 1) * iBlockX]);
       }
       else
       {
         uc4LocalData[iLocalPixOffset] = {0,0,0,0};
       }

       // Read bottom 2 rows of workgroup LMEM block
       if (iLocalIdY < 2)
       {
         // increase local offset by 1 workgroup LMEM block height
         iLocalPixOffset += (iBlockY * iLocalPixPitch);

         if (((iDevYPrime + iBlockY) < iImageHeight) &&
             ((iGroupIdX + 1) * iBlockX < iImageWidth) )
         {
           // read in from GMEM (reaching down 1 workgroup LMEM block height and left 1 pixel) if source offset is within image boundaries
           uc4LocalData[iLocalPixOffset] = unpack(uiInputImage[(iDevYPrime + iBlockY) * iImageX +
		   (iGroupIdX + 1) * iBlockX]);
         }
         else
         {
           uc4LocalData[iLocalPixOffset] = {0,0,0,0};
         }
       }
     }

    } // all loads complete: source shared-memory barrier
    for(int lane=0;lane<iNumThreads;++lane)
    {
     // Get parent image x and y pixel coordinates from global ID,
     // and compute offset into parent GMEM data
     int iLocalIdX = lane % iBlockDimX;
     int iLocalIdY = lane / iBlockDimX;
     int iGroupIdX = team % iTeamX;
     int iGroupIdY = team / iTeamX;
     int iBlockX = iBlockDimX;
     int iBlockY = iBlockDimY;
     int iImagePosX = iGroupIdX * iBlockX + iLocalIdX;
     int iDevYPrime = iGroupIdY * iBlockY + iLocalIdY - 1;  // Shift offset up 1 radius (1 row) for reads
     int iImageX = iImageWidth;

     int iDevGMEMOffset = iDevYPrime * iImageX + iImagePosX;

     // Compute initial offset of current pixel within work group LMEM block
     int iLocalPixOffset = iLocalIdY * iLocalPixPitch + iLocalIdX + 1;


     // Compute
     // reset accumulators
     float fMedianEstimate[3] = {128.0f, 128.0f, 128.0f};
     float fMinBound[3] = {0.0f, 0.0f, 0.0f};
     float fMaxBound[3] = {255.0f, 255.0f, 255.0f};

     // now find the median using a binary search - Divide and Conquer 256 gv levels for 8 bit plane
     for(int iSearch = 0; iSearch < 8; iSearch++)  // for 8 bit data, use 0..8.  For 16 bit data, 0..16. More iterations for more bits.
     {
       unsigned int uiHighCount [3] = {0, 0, 0};

       // set local offset and kernel offset
       iLocalPixOffset = (iLocalIdY * iLocalPixPitch) + iLocalIdX;

       // Row1 Left Pix (RGB)
       uiHighCount[0] += (fMedianEstimate[0] < uc4LocalData[iLocalPixOffset].x);
       uiHighCount[1] += (fMedianEstimate[1] < uc4LocalData[iLocalPixOffset].y);
       uiHighCount[2] += (fMedianEstimate[2] < uc4LocalData[iLocalPixOffset++].z);

       // Row1 Middle Pix (RGB)
       uiHighCount[0] += (fMedianEstimate[0] < uc4LocalData[iLocalPixOffset].x);
       uiHighCount[1] += (fMedianEstimate[1] < uc4LocalData[iLocalPixOffset].y);
       uiHighCount[2] += (fMedianEstimate[2] < uc4LocalData[iLocalPixOffset++].z);

       // Row1 Right Pix (RGB)
       uiHighCount[0] += (fMedianEstimate[0] < uc4LocalData[iLocalPixOffset].x);
       uiHighCount[1] += (fMedianEstimate[1] < uc4LocalData[iLocalPixOffset].y);
       uiHighCount[2] += (fMedianEstimate[2] < uc4LocalData[iLocalPixOffset].z);

       // set the offset into SMEM for next row
       iLocalPixOffset += (iLocalPixPitch - 2);

       // Row2 Left Pix (RGB)
       uiHighCount[0] += (fMedianEstimate[0] < uc4LocalData[iLocalPixOffset].x);
       uiHighCount[1] += (fMedianEstimate[1] < uc4LocalData[iLocalPixOffset].y);
       uiHighCount[2] += (fMedianEstimate[2] < uc4LocalData[iLocalPixOffset++].z);

       // Row2 Middle Pix (RGB)
       uiHighCount[0] += (fMedianEstimate[0] < uc4LocalData[iLocalPixOffset].x);
       uiHighCount[1] += (fMedianEstimate[1] < uc4LocalData[iLocalPixOffset].y);
       uiHighCount[2] += (fMedianEstimate[2] < uc4LocalData[iLocalPixOffset++].z);

       // Row2 Right Pix (RGB)
       uiHighCount[0] += (fMedianEstimate[0] < uc4LocalData[iLocalPixOffset].x);
       uiHighCount[1] += (fMedianEstimate[1] < uc4LocalData[iLocalPixOffset].y);
       uiHighCount[2] += (fMedianEstimate[2] < uc4LocalData[iLocalPixOffset].z);

       // set the offset into SMEM for next row
       iLocalPixOffset += (iLocalPixPitch - 2);

       // Row3 Left Pix (RGB)
       uiHighCount[0] += (fMedianEstimate[0] < uc4LocalData[iLocalPixOffset].x);
       uiHighCount[1] += (fMedianEstimate[1] < uc4LocalData[iLocalPixOffset].y);
       uiHighCount[2] += (fMedianEstimate[2] < uc4LocalData[iLocalPixOffset++].z);

       // Row3 Middle Pix (RGB)
       uiHighCount[0] += (fMedianEstimate[0] < uc4LocalData[iLocalPixOffset].x);
       uiHighCount[1] += (fMedianEstimate[1] < uc4LocalData[iLocalPixOffset].y);
       uiHighCount[2] += (fMedianEstimate[2] < uc4LocalData[iLocalPixOffset++].z);

       // Row3 Right Pix (RGB)
       uiHighCount[0] += (fMedianEstimate[0] < uc4LocalData[iLocalPixOffset].x);
       uiHighCount[1] += (fMedianEstimate[1] < uc4LocalData[iLocalPixOffset].y);
       uiHighCount[2] += (fMedianEstimate[2] < uc4LocalData[iLocalPixOffset].z);

       //********************************
       // reset the appropriate bound, depending upon counter
       if(uiHighCount[0] > 4)
       {
         fMinBound[0] = fMedianEstimate[0];
       }
       else
       {
         fMaxBound[0] = fMedianEstimate[0];
       }

       if(uiHighCount[1] > 4)
       {
         fMinBound[1] = fMedianEstimate[1];
       }
       else
       {
         fMaxBound[1] = fMedianEstimate[1];
       }

       if(uiHighCount[2] > 4)
       {
         fMinBound[2] = fMedianEstimate[2];
       }
       else
       {
         fMaxBound[2] = fMedianEstimate[2];
       }

       // refine the estimate
       fMedianEstimate[0] = 0.5f * (fMaxBound[0] + fMinBound[0]);
       fMedianEstimate[1] = 0.5f * (fMaxBound[1] + fMinBound[1]);
       fMedianEstimate[2] = 0.5f * (fMaxBound[2] + fMinBound[2]);
     }

     // pack into a monochrome unsigned int
     unsigned int uiPackedPix = 0x000000FF & (unsigned int)(fMedianEstimate[0] + 0.5f);
     uiPackedPix |= 0x0000FF00 & (((unsigned int)(fMedianEstimate[1] + 0.5f)) << 8);
     uiPackedPix |= 0x00FF0000 & (((unsigned int)(fMedianEstimate[2] + 0.5f)) << 16);

     // Write out to GMEM with restored offset
     if((iDevYPrime + 1 < iImageHeight) && (iImagePosX < iImageWidth))
     {
       uiDest[iDevGMEMOffset + iImageX] = uiPackedPix;
     }
    }
  }

  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  return time;
}
