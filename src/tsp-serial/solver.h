/*
TSP_GPU: This code is a GPU-accelerated heuristic solver for the
symmetric Traveling Salesman Problem that is based on iterative hill
climbing with 2-opt local search.

Copyright (c) 2014-2020, Texas State University. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

 * Redistributions of source code must retain the above copyright
 notice, this list of conditions and the following disclaimer.
 * Redistributions in binary form must reproduce the above copyright
 notice, this list of conditions and the following disclaimer in the
 documentation and/or other materials provided with the distribution.
 * Neither the name of Texas State University nor the names of its
 contributors may be used to endorse or promote products derived from
 this software without specific prior written permission.

 THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
 ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
 WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 DISCLAIMED. IN NO EVENT SHALL TEXAS STATE UNIVERSITY BE LIABLE FOR ANY
 DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
 (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
 LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
 ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
 SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

Authors: Martin Burtscher

URL: The latest version of this code is available at
https://userweb.cs.txstate.edu/~burtscher/research/TSP_GPU/.

Publication: This work is described in detail in the following paper.
Molly A. O'Neil and Martin Burtscher. Rethinking the Parallelization of
Random-Restart Hill Climbing. Proceedings of the Eighth Workshop on General
Purpose Processing Using GPUs (10 pages). February 2015.
 */


#ifndef TSP_SOLVER_H
#define TSP_SOLVER_H
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdio>
#include <cstdlib>

static constexpr int tilesize=128;
static int best_thread_count(int cities)
{
  int max, best, threads, smem, blocks, thr, perf, bthr;

  max = cities - 2;
  if (max > 256) max = 256;
  best = 0;
  bthr = 4;
  for (threads = 1; threads <= max; threads++) {
    smem = sizeof(int) * threads + 2 * sizeof(float) * tilesize + sizeof(int) * tilesize;
    blocks = (16384 * 2) / smem;
    if (blocks > 16) blocks = 16;
    thr = (threads + 31) / 32 * 32;
    while (blocks * thr > 2048) blocks--;
    perf = threads * blocks;
    if (perf > best) {
      best = perf;
      bthr = threads;
    }
  }

  return bthr;
}


static float LCG_random(unsigned int *seed) {
  const unsigned int m=2147483648u, a=26757677u, c=1;
  *seed=(a*(*seed)+c)%m;
  return (float)(*seed)/(float)m;
}
static int distance_xy(float ax,float ay,float bx,float by) {
  return int(sqrtf((ax-bx)*(ax-bx)+(ay-by)*(ay-by)));
}
struct Tour {
  std::vector<float> x,y;
  unsigned int seed=0;
  int length=0, climbs=0;
};
struct Lane {
  int minimum,mini,minj,change,term;
  float xi0,yi0,xi1,yi1,xj1,yj1;
};
struct TeamWorkspace {
  Tour tour;
  std::vector<int> buf;
  std::vector<Lane> lane;
  std::vector<float> shared;
  float px_s[tilesize],py_s[tilesize],bf_s[tilesize];
  TeamWorkspace(int cities,int dim):buf(cities),lane(dim),shared(dim<4 ? 4 : dim) {
    tour.x.resize(cities+1); tour.y.resize(cities+1);
  }
};
// Serial phases complete every logical lane before the corresponding barrier.
// OMP shared minima/terms are float; CUDA uses int. Retain the OMP types.
static void solve_into(const std::vector<float>& x,const std::vector<float>& y,
                       int bid,int dim,TeamWorkspace& workspace) {
  int cities=(int)x.size();
  Tour& t=workspace.tour;
  t.climbs=0; t.length=0;
  std::vector<int>& buf=workspace.buf;
  std::vector<Lane>& lane=workspace.lane;
  std::vector<float>& shared=workspace.shared;
  float* px_s=workspace.px_s;
  float* py_s=workspace.py_s;
  float* bf_s=workspace.bf_s;
  for(int lid=0;lid<dim;++lid) {
    for(int i=lid;i<cities;i+=dim) t.x[i]=x[i];
    for(int i=lid;i<cities;i+=dim) t.y[i]=y[i];
  }
  t.seed=(unsigned int)bid;
  for(int i=1;i<cities;++i) {
    int j=int(LCG_random(&t.seed)*(cities-1))+1;
    if(j>=cities) {
      fprintf(stderr,"source RNG produced out-of-range shuffle index\n");
      std::exit(2);
    }
    std::swap(t.x[i],t.x[j]); std::swap(t.y[i],t.y[j]);
  }
  t.x[cities]=t.x[0]; t.y[cities]=t.y[0];
  int minimum;
  do {
    for(int lid=0;lid<dim;++lid) {
      for(int i=lid;i<cities;i+=dim)
        buf[i]=-distance_xy(t.x[i],t.y[i],t.x[i+1],t.y[i+1]);
      lane[lid].minimum=0; lane[lid].mini=1; lane[lid].minj=0;
    }
    for(int ii=0;ii<cities-2;ii+=dim) {
      for(int lid=0;lid<dim;++lid) {
        int i=ii+lid;
        Lane& a=lane[lid];
        if(i<cities-2) {
          a.minimum-=buf[i];
          a.xi0=t.x[i]; a.yi0=t.y[i]; a.xi1=t.x[i+1]; a.yi1=t.y[i+1];
          a.xj1=t.x[cities]; a.yj1=t.y[cities];
        }
      }
      for(int jj=cities-1;jj>=ii+2;jj-=tilesize) {
        int bound=jj-tilesize+1;
        for(int lid=0;lid<dim;++lid)
          for(int k=lid;k<tilesize;k+=dim)
            if(k+bound>=ii+2) {
              px_s[k]=t.x[k+bound]; py_s[k]=t.y[k+bound]; bf_s[k]=buf[k+bound];
            }
        for(int lid=0;lid<dim;++lid) {
          int i=ii+lid;
          Lane& a=lane[lid];
          int lower=bound;
          if(lower<i+2) lower=i+2;
          for(int j=jj;j>=lower;--j) {
            int jm=j-bound;
            float xj0=px_s[jm],yj0=py_s[jm];
            int change=bf_s[jm]
              +distance_xy(a.xi0,a.yi0,xj0,yj0)
              +distance_xy(a.xi1,a.yi1,a.xj1,a.yj1);
            a.xj1=xj0; a.yj1=yj0;
            if(a.minimum>change) { a.minimum=change; a.mini=i; a.minj=j; }
          }
        }
      }
      for(int lid=0;lid<dim;++lid)
        if(ii+lid<cities-2) lane[lid].minimum+=buf[ii+lid];
    }
    ++t.climbs;
    for(int lid=0;lid<dim;++lid) shared[lid]=lane[lid].change=lane[lid].minimum;
    int j=dim;
    do {
      int k=(j+1)/2;
      for(int lid=0;lid+k<j;++lid) {
        int tmp=shared[lid+k];
        if(lane[lid].change>tmp) lane[lid].change=tmp;
        shared[lid]=lane[lid].change;
      }
      j=k;
    } while(j>1);
    minimum=shared[0];
    // Source equal-minimum writes race. Ascending publication selects the
    // highest tied lane, a permitted winner, deterministically.
    for(int lid=0;lid<dim;++lid)
      if(lane[lid].minimum==minimum) shared[1]=lid;
    int winner=int(shared[1]);
    shared[2]=lane[winner].mini+1; shared[3]=lane[winner].minj;
    int mini=shared[2],sum=int(shared[3])+mini;
    for(int lid=0;lid<dim;++lid)
      for(int i=lid;i+i<sum;i+=dim)
        if(mini<=i) {
          int j2=sum-i;
          std::swap(t.x[i],t.x[j2]); std::swap(t.y[i],t.y[j2]);
        }
  } while(minimum<0);
  for(int lid=0;lid<dim;++lid) {
    lane[lid].term=0;
    for(int i=lid;i<cities;i+=dim)
      lane[lid].term+=distance_xy(t.x[i],t.y[i],t.x[i+1],t.y[i+1]);
    shared[lid]=lane[lid].term;
  }
  int j=dim;
  do {
    int k=(j+1)/2;
    for(int lid=0;lid+k<j;++lid) lane[lid].term+=shared[lid+k];
    for(int lid=0;lid+k<j;++lid) shared[lid]=lane[lid].term;
    j=k;
  } while(j>1);
  t.length=lane[0].term;
}
#ifdef TSP_TEST
static Tour solve(const std::vector<float>& x,const std::vector<float>& y,int bid,int dim) {
  TeamWorkspace workspace((int)x.size(),dim);
  solve_into(x,y,bid,dim,workspace);
  return workspace.tour;
}
#endif
#endif
