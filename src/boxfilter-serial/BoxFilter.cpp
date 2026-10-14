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

#include "boxfilter.h"
#include <chrono>
#include <cstdio>
#include <cmath>
#include <stdexcept>
typedef struct __attribute__((__aligned__(4)))
{
  unsigned char x;
  unsigned char y;
  unsigned char z;
  unsigned char w;
} uchar4;

typedef struct __attribute__((__aligned__(16)))
{
  float x;
  float y;
  float z;
  float w;
} float4;



inline unsigned DivUp(unsigned a, unsigned b){
    return (a % b != 0) ? (a / b + 1) : (a / b);
}

// Helper function to convert float[4] rgba color to 32-bit unsigned integer
//*****************************************************************
float4 rgbaUintToFloat4(unsigned int c)
{
    float4 rgba;
    rgba.x = c & 0xff;
    rgba.y = (c >> 8) & 0xff;
    rgba.z = (c >> 16) & 0xff;
    rgba.w = (c >> 24) & 0xff;
    return rgba;
}

uchar4 rgbaUintToUchar4(unsigned int c)
{
    uchar4 rgba;
    rgba.x = c & 0xff;
    rgba.y = (c >> 8) & 0xff;
    rgba.z = (c >> 16) & 0xff;
    rgba.w = (c >> 24) & 0xff;
    return rgba;
}

// Inline device function to convert floating point rgba color to 32-bit unsigned integer
unsigned int rgbaFloat4ToUint(float4 rgba, float fScale)
{
    unsigned int uiPackedPix = 0U;
    uiPackedPix |= 0x000000FF & (unsigned int)(rgba.x * fScale);
    uiPackedPix |= 0x0000FF00 & (((unsigned int)(rgba.y * fScale)) << 8);
    uiPackedPix |= 0x00FF0000 & (((unsigned int)(rgba.z * fScale)) << 16);
    uiPackedPix |= 0xFF000000 & (((unsigned int)(rgba.w * fScale)) << 24);
    return uiPackedPix;
}

inline float4 operator*(float4 a, float4 b)
{
    return {a.x * b.x, a.y * b.y, a.z * b.z,  a.w * b.w};
}

inline void operator+=(float4 &a, float4 b)
{
    a.x += b.x;
    a.y += b.y;
    a.z += b.z;
    a.w += b.w;
}

inline void operator-=(float4 &a, float4 b)
{
    a.x -= b.x;
    a.y -= b.y;
    a.z -= b.z;
    a.w -= b.w;
}

static void validateFilter(int w,int h,int radius,float scale) {
  if(w<1 || h<1 || radius<0 || radius>127 || h<2*radius+1 ||
     !std::isfinite(scale) || scale<0 || scale>1.0f/(2.0f*radius+1.0f))
    throw std::runtime_error("Unsafe dimensions/radius/scale");
}
void BoxFilterSerial ( unsigned int *uiInput,
                    unsigned int *uiTmp,
                    unsigned int *uiDevOutput,
                    const int uiWidth,
                    const int uiHeight,
                    const int iRadius,
                    const float fScale,
                    const int iCycles )
{
  validateFilter(uiWidth,uiHeight,iRadius,fScale);
  const int szMaxWorkgroupSize = 256;
  const int iRadiusAligned = ((iRadius + 15)/16) * 16;  // 16
  unsigned int uiNumOutputPix = 64;  // Default output pix per workgroup

  if (szMaxWorkgroupSize < (iRadiusAligned + uiNumOutputPix + iRadius))
    uiNumOutputPix = szMaxWorkgroupSize - iRadiusAligned - iRadius;

  // Set team and thread sizes for row kernel // Workgroup padded left and right
  const int uiBlockWidth = DivUp(uiWidth, uiNumOutputPix);
  const int numTeams = uiHeight * uiBlockWidth;
  const int blockSize = iRadiusAligned + uiNumOutputPix + iRadius;

  auto start = std::chrono::steady_clock::now();

  for (int i = 0; i < iCycles; i++) {
    // Launch row kernel
    for(int team=0;team<numTeams;++team)
    {
      uchar4 uc4LocalData[256]; // bounded full logical halo, including tested radii
      for(int lid=0;lid<blockSize;++lid)
      {
        int gidx = team % uiBlockWidth;
        int gidy = team / uiBlockWidth;

        int globalPosX = gidx * uiNumOutputPix + lid - iRadiusAligned;
        int globalPosY = gidy;
        int iGlobalOffset = globalPosY * uiWidth + globalPosX;

        // Read global data into LMEM
        if (globalPosX >= 0 && globalPosX < uiWidth)
            // IBM xlc: no known conversion from 'unsigned int *' to 'uchar4 *'
            uc4LocalData[lid] = rgbaUintToUchar4(uiInput[iGlobalOffset]);
        else
            uc4LocalData[lid] = {0, 0, 0, 0};

      } // all halo loads complete: source barrier
      for(int lid=0;lid<blockSize;++lid)
      {
        int gidx = team % uiBlockWidth;
        int gidy = team / uiBlockWidth;

        int globalPosX = gidx * uiNumOutputPix + lid - iRadiusAligned;
        int globalPosY = gidy;
        int iGlobalOffset = globalPosY * uiWidth + globalPosX;



        if((globalPosX >= 0) && (globalPosX < uiWidth) && (lid >= iRadiusAligned) &&
           (lid < (iRadiusAligned + (int)uiNumOutputPix)))
        {
            // Init summation registers to zero
            float4 f4Sum = {0.0f, 0.0f, 0.0f, 0.0f};

            // Do summation, using inline function to break up uint value from LMEM into independent RGBA values
            int iOffsetX = lid - iRadius;
            int iLimit = iOffsetX + (2 * iRadius) + 1;
            for(; iOffsetX < iLimit; iOffsetX++)
            {
                f4Sum.x += uc4LocalData[iOffsetX].x;
                f4Sum.y += uc4LocalData[iOffsetX].y;
                f4Sum.z += uc4LocalData[iOffsetX].z;
                f4Sum.w += uc4LocalData[iOffsetX].w;
            }

            // Use inline function to scale and convert registers to packed RGBA values in a uchar4,
            // and write back out to GMEM
            uiTmp[iGlobalOffset] = rgbaFloat4ToUint(f4Sum, fScale);
        }
      }
    }

    // Launch column kernel
    for (int globalPosX = 0; globalPosX < uiWidth; globalPosX++) {
      unsigned int* uiInputImage = &uiTmp[globalPosX];
      unsigned int* uiOutputImage = &uiDevOutput[globalPosX];

      float4 f4Sum;
      float4 f4iRadius = {(float)iRadius, (float)iRadius, (float)iRadius, (float)iRadius};
      float4 top_color = rgbaUintToFloat4(uiInputImage[0]);
      float4 bot_color = rgbaUintToFloat4(uiInputImage[(uiHeight - 1) * uiWidth]);

      f4Sum = top_color * f4iRadius;
      for (int y = 0; y < iRadius + 1; y++)
      {
          f4Sum += rgbaUintToFloat4(uiInputImage[y * uiWidth]);
      }
      uiOutputImage[0] = rgbaFloat4ToUint(f4Sum, fScale);
      for(int y = 1; y < iRadius + 1; y++)
      {
          f4Sum += rgbaUintToFloat4(uiInputImage[(y + iRadius) * uiWidth]);
          f4Sum -= top_color;
          uiOutputImage[y * uiWidth] = rgbaFloat4ToUint(f4Sum, fScale);
      }

      for(int y = iRadius + 1; y < uiHeight - iRadius; y++)
      {
          f4Sum += rgbaUintToFloat4(uiInputImage[(y + iRadius) * uiWidth]);
          f4Sum -= rgbaUintToFloat4(uiInputImage[((y - iRadius) * uiWidth) - uiWidth]);
          uiOutputImage[y * uiWidth] = rgbaFloat4ToUint(f4Sum, fScale);
      }

      for (int y = uiHeight - iRadius; y < uiHeight; y++)
      {
          f4Sum += bot_color;
          f4Sum -= rgbaUintToFloat4(uiInputImage[((y - iRadius) * uiWidth) - uiWidth]);
          uiOutputImage[y * uiWidth] = rgbaFloat4ToUint(f4Sum, fScale);
      }
    }
  }
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average kernel execution time %f (us)\n", (time * 1e-3f) / iCycles);
}
