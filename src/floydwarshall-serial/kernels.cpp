/*
   Copyright (c) 2015-2016 Advanced Micro Devices, Inc. All rights reserved.

   Permission is hereby granted, free of charge, to any person obtaining a copy
   of this software and associated documentation files (the "Software"), to deal
   in the Software without restriction, including without limitation the rights
   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
   copies of the Software, and to permit persons to whom the Software is
   furnished to do so, subject to the following conditions:

   The above copyright notice and this permission notice shall be included in
   all copies or substantial portions of the Software.

   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
   THE SOFTWARE.
   */
// Modified 2026-10-15: canonical serial OMP body, separate non-LTO TU.
#include "kernels.h"
#include "reference.h"
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((noinline,noipa))
#endif
void floydWarshall(unsigned int *pathDistanceMatrix,unsigned int *pathMatrix,unsigned int numNodes) {
  unsigned int numPasses=numNodes;
      for(unsigned int k = 0; k < numPasses; k++)
      {
        for(unsigned int y = 0; y < numNodes; ++y)
        {
          for(unsigned int x = 0; x < numNodes; ++x)
          {
            unsigned int distanceYtoX = pathDistanceMatrix[y*numNodes + x];
            unsigned int distanceYtoK = pathDistanceMatrix[y*numNodes + k];
            unsigned int distanceKtoX = pathDistanceMatrix[k*numNodes + x];
            unsigned int indirectDistance = distanceYtoK + distanceKtoX;

            if(indirectDistance < distanceYtoX)
            {
              pathDistanceMatrix[y*numNodes + x] = indirectDistance;
              pathMatrix[y*numNodes + x]         = k;
            }
          }
        }
      }
}
