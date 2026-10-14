/*
 * Copyright (c) 2016 University of Cordoba and University of Illinois
 * All rights reserved.
 *
 * Developed by:    IMPACT Research Group
 *                  University of Cordoba and University of Illinois
 *                  http://impact.crhc.illinois.edu/
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * with the Software without restriction, including without limitation the 
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 *      > Redistributions of source code must retain the above copyright notice,
 *        this list of conditions and the following disclaimers.
 *      > Redistributions in binary form must reproduce the above copyright
 *        notice, this list of conditions and the following disclaimers in the
 *        documentation and/or other materials provided with the distribution.
 *      > Neither the names of IMPACT Research Group, University of Cordoba, 
 *        University of Illinois nor the names of its contributors may be used 
 *        to endorse or promote products derived from this Software without 
 *        specific prior written permission.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE 
 * CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS WITH
 * THE SOFTWARE.
 *
 */

#include <math.h>
#include "support/common.h"

void call_RANSAC_kernel_block(int blocks,int threads,float *params,flowvector *vectors,
    int count,int iterations,int threshold,float convergence,int *next,int *candidates,int *outliers) {
  for(int block=0;block<blocks;++block)
    for(int iteration=block;iteration<iterations;iteration+=blocks) {
      const float *p=params+4*iteration;
      if(p[0]==-2011) continue;
      int total=0;
      for(int lane=0;lane<threads;++lane) {
        int local=0;
        for(int i=lane;i<count;i+=threads) {
          const flowvector v=vectors[i];
          const float ex=v.x+(int((v.x-p[0])*p[2])-int((v.y-p[1])*p[3]))-v.vx;
          const float ey=v.y+(int((v.y-p[1])*p[2])+int((v.x-p[0])*p[3]))-v.vy;
          if(fabs(ex)>=threshold || fabs(ey)>=threshold) ++local;
        }
        total+=local;
      }
      if(total<count*convergence) {
        const int index=(*next)++;
        candidates[index]=iteration;outliers[index]=total;
      }
    }
}
