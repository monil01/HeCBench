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


// Validation only: direct source pair enumeration, independent of tiled solver.
#define TSP_TEST
#include "main.cpp"
#include <cstdint>
#include <numeric>
#include <string>

static void require(bool ok,const char* what) {
  if(!ok) { fprintf(stderr,"accuracy FAIL: %s\n",what); std::exit(3); }
}
static int source_distance(float ax,float ay,float bx,float by) {
  return int(sqrtf((ax-bx)*(ax-bx)+(ay-by)*(ay-by)));
}
static Tour source_cpu(const std::vector<float>& x,const std::vector<float>& y,int bid,int dim) {
  Tour t; t.x=x; t.y=y; t.x.push_back(x[0]); t.y.push_back(y[0]);
  unsigned int seed=(unsigned int)bid;
  for(int i=1;i<(int)x.size();++i) {
    seed=(26757677u*seed+1u)%2147483648u;
    float random=(float)seed/(float)2147483648u;
    int j=int(random*(int(x.size())-1))+1;
    require(j<(int)x.size(),"reference RNG range");
    float tmp=t.x[i]; t.x[i]=t.x[j]; t.x[j]=tmp;
    tmp=t.y[i]; t.y[i]=t.y[j]; t.y[j]=tmp;
  }
  t.seed=seed;
  int n=(int)x.size();
  for(;;) {
    ++t.climbs;
    std::vector<int> minima(dim,0),left(dim,1),right(dim,0);
    // Same source i striding, descending j and strict update; no tile buffers.
    for(int lid=0;lid<dim;++lid)
      for(int i=lid;i<n-2;i+=dim)
        for(int j=n-1;j>=i+2;--j) {
          int delta=-source_distance(t.x[i],t.y[i],t.x[i+1],t.y[i+1])
            -source_distance(t.x[j],t.y[j],t.x[j+1],t.y[j+1])
            +source_distance(t.x[i],t.y[i],t.x[j],t.y[j])
            +source_distance(t.x[i+1],t.y[i+1],t.x[j+1],t.y[j+1]);
          if(delta<minima[lid]) { minima[lid]=delta; left[lid]=i; right[lid]=j; }
        }
    int best=0,winner=0;
    for(int lid=0;lid<dim;++lid)
      if(minima[lid]<=best) { best=minima[lid]; winner=lid; }
    if(best>=0) break;
    int a=left[winner]+1,b=right[winner];
    while(a<b) {
      float tmp=t.x[a]; t.x[a]=t.x[b]; t.x[b]=tmp;
      tmp=t.y[a]; t.y[a]=t.y[b]; t.y[b]=tmp; ++a; --b;
    }
  }
  int total=0;
  for(int i=0;i<n;++i) total+=source_distance(t.x[i],t.y[i],t.x[i+1],t.y[i+1]);
  t.length=total;
  return t;
}
// Independent staged binary32 metric and long-double Euclidean assessment.
static int metric(float ax,float ay,float bx,float by) {
  volatile float dx=ax-bx,dy=ay-by;
  volatile float xx=dx*dx,yy=dy*dy;
  volatile float q=xx+yy;
  volatile float root=std::sqrt(q);
  return (int)root;
}
static int real_metric(float ax,float ay,float bx,float by) {
  long double dx=(long double)ax-bx,dy=(long double)ay-by;
  return (int)std::sqrt(dx*dx+dy*dy);
}
static int total(const Tour& t) {
  int sum=0;
  for(size_t i=0;i+1<t.x.size();++i) sum+=metric(t.x[i],t.y[i],t.x[i+1],t.y[i+1]);
  return sum;
}
static unsigned long long pair_checks=0,real_differences=0,permutations=0,real_improvements=0;
static void independent(const Tour& t,const std::vector<float>& x,const std::vector<float>& y,
                        bool all_deltas) {
  int n=(int)x.size();
  require(t.x.size()==x.size()+1 && t.y.size()==y.size()+1,"tour shape");
  require(t.x[0]==x[0] && t.y[0]==y[0] && t.x[n]==x[0] && t.y[n]==y[0],"fixed city and closure");
  std::vector<bool> seen(n,false);
  for(int i=0;i<n;++i) {
    int found=-1;
    for(int k=0;k<n;++k)
      if(!seen[k] && t.x[i]==x[k] && t.y[i]==y[k]) { found=k; break; }
    require(found>=0,"coordinate multiset permutation"); seen[found]=true;
  }
  require(total(t)==t.length,"all-edge integer length");
  ++permutations;
  for(int i=0;i<n-2;++i)
    for(int j=i+2;j<n;++j) {
      int old=metric(t.x[i],t.y[i],t.x[i+1],t.y[i+1])
        +metric(t.x[j],t.y[j],t.x[j+1],t.y[j+1]);
      int fresh=metric(t.x[i],t.y[i],t.x[j],t.y[j])
        +metric(t.x[i+1],t.y[i+1],t.x[j+1],t.y[j+1]);
      int delta=fresh-old;
      require(delta>=0,"full terminal 2-opt neighborhood local optimality");
      ++pair_checks;
      int real_delta=real_metric(t.x[i],t.y[i],t.x[j],t.y[j])
        +real_metric(t.x[i+1],t.y[i+1],t.x[j+1],t.y[j+1])
        -real_metric(t.x[i],t.y[i],t.x[i+1],t.y[i+1])
        -real_metric(t.x[j],t.y[j],t.x[j+1],t.y[j+1]);
      if(real_delta!=delta) ++real_differences;
      if(real_delta<0) ++real_improvements;
      if(all_deltas) {
        Tour reversed=t;
        std::reverse(reversed.x.begin()+i+1,reversed.x.begin()+j+1);
        std::reverse(reversed.y.begin()+i+1,reversed.y.begin()+j+1);
        require(total(reversed)-t.length==delta,"2-opt edge delta equals actual reversal");
      }
    }
}
static void equal(const Tour& a,const Tour& b) {
  require(a.x==b.x && a.y==b.y,"full source CPU coordinate tour");
  require(a.seed==b.seed && a.length==b.length && a.climbs==b.climbs,"source length/RNG/climbs");
}
static void fixtures() {
  require(metric(0,0,3,4)==5 && metric(0,0,1,1)==1,"known Euclidean/truncation metric");
  unsigned int s=0;
  require(LCG_random(&s)==(float)1/2147483648u && s==1,"LCG seed0 first step");
  require(best_thread_count(493)>0,"lane tuning");
  for(unsigned int bid=0;bid<24;++bid) {
    unsigned int state=bid;
    uint64_t independent_state=bid;
    for(int i=1;i<493;++i) {
      float r=LCG_random(&state);
      independent_state=(26757677ull*independent_state+1ull)%2147483648ull;
      require(state==independent_state,"all standard LCG integer states");
      volatile float expected_seed=(float)independent_state;
      float expected=expected_seed/2147483648.0f;
      require(r==expected,"all standard LCG float outputs");
      int index=int(r*492)+1;
      require(index>=1 && index<493,"all standard shuffle indices");
    }
  }
  // Every ordering of five known integer-grid cities, preserving city0.
  std::vector<float> x={0,3,3,0,1},y={0,0,4,4,2};
  std::vector<int> p={1,2,3,4};
  int cases=0,exhaustive_best=INT_MAX;
  do {
    std::vector<float> a={x[0]},b={y[0]};
    for(int k:p) { a.push_back(x[k]); b.push_back(y[k]); }
    Tour raw; raw.x=a; raw.y=b; raw.x.push_back(a[0]); raw.y.push_back(b[0]);
    raw.length=total(raw);
    if(raw.length<exhaustive_best) exhaustive_best=raw.length;
    // Check the edge identity on every raw permutation, including improving
    // and worsening moves, rather than just the solver's terminal tours.
    for(int i=0;i<3;++i)
      for(int j=i+2;j<5;++j) {
        int delta=metric(raw.x[i],raw.y[i],raw.x[j],raw.y[j])
          +metric(raw.x[i+1],raw.y[i+1],raw.x[j+1],raw.y[j+1])
          -metric(raw.x[i],raw.y[i],raw.x[i+1],raw.y[i+1])
          -metric(raw.x[j],raw.y[j],raw.x[j+1],raw.y[j+1]);
        Tour changed=raw;
        std::reverse(changed.x.begin()+i+1,changed.x.begin()+j+1);
        std::reverse(changed.y.begin()+i+1,changed.y.begin()+j+1);
        require(total(changed)-raw.length==delta,"exhaustive raw-tour 2-opt identity");
      }
    for(int dim: {1,2,3,4,5,7}) {
      Tour t=solve(a,b,cases%4,dim);
      equal(t,source_cpu(a,b,cases%4,dim));
      independent(t,a,b,true);
      ++cases;
    }
  } while(std::next_permutation(p.begin(),p.end()));
  require(exhaustive_best==14,"five-city exhaustive known optimum fixture");
  // Four rectangle cities: globally best tour length is 14 (fixture only).
  std::vector<float> rx={0,3,3,0},ry={0,0,4,4};
  for(int bid=0;bid<8;++bid) {
    Tour t=solve(rx,ry,bid,3);
    require(t.length==14,"rectangle exact known optimum fixture");
    independent(t,rx,ry,true);
  }
  // Coincident points stress equal minima/no-improvement and odd reductions.
  std::vector<float> z(9,0);
  for(int dim: {1,3,7,9,96,127,128,255,256}) {
    Tour t=solve(z,z,2,dim);
    equal(t,source_cpu(z,z,2,dim));
    require(t.length==0 && t.climbs==1,"zero-distance limiting fixture");
    independent(t,z,z,true);
  }
  printf("fixtures PASS: %d exhaustive order/lane cases, rectangle and degenerate/tie cases\n",cases);
}
int main(int argc,char** argv) {
  fixtures();
  if(argc==1) return 0;
  require(argc==3,"accuracy arguments: input capture");
  std::vector<float> x,y;
  require(read_cities(argv[1],x,y),"accuracy input");
  unsigned long long metric_pairs=0,metric_real_differences=0;
  for(size_t i=0;i<x.size();++i)
    for(size_t j=0;j<x.size();++j) {
      int d=metric(x[i],y[i],x[j],y[j]);
      require(d==source_distance(x[i],y[i],x[j],y[j]),"all-city staged FP32 metric");
      if(d!=real_metric(x[i],y[i],x[j],y[j])) ++metric_real_differences;
      ++metric_pairs;
    }
  printf("metric PASS: %llu exact staged-FP32 pairs; %llu differ from floor(real Euclidean)\n",
    metric_pairs,metric_real_differences);
  FILE* f=fopen(argv[2],"rb"); require(f!=nullptr,"capture open");
  int h[3];
  require(fread(h,sizeof(int),3,f)==3 && h[0]==(int)x.size() && h[1]>0 && h[2]>0,"capture header");
  unsigned long long records=0;
  for(int rep=0;rep<h[2];++rep)
    for(int bid=0;bid<h[1];++bid) {
      int r,b; Tour t; t.x.resize(h[0]+1); t.y.resize(h[0]+1);
      require(fread(&r,sizeof r,1,f)==1 && fread(&b,sizeof b,1,f)==1 &&
        fread(&t.seed,sizeof t.seed,1,f)==1 && fread(&t.length,sizeof t.length,1,f)==1 &&
        fread(&t.climbs,sizeof t.climbs,1,f)==1 &&
        fread(t.x.data(),sizeof(float),h[0]+1,f)==size_t(h[0]+1) &&
        fread(t.y.data(),sizeof(float),h[0]+1,f)==size_t(h[0]+1),"full capture record");
      require(r==rep && b==bid,"capture repeat/team order");
      equal(t,source_cpu(x,y,bid,best_thread_count(h[0])));
      independent(t,x,y,false);
      ++records;
      if(bid==h[1]-1) { printf("repeat %d source/math PASS\n",rep); fflush(stdout); }
    }
  require(fgetc(f)==EOF,"no trailing capture bytes"); fclose(f);
  printf("PASS: %llu actual records, full tours/lengths/LCG/climbs exact; %llu permutations; %llu terminal pairs; %llu FP32-vs-real delta differences (not relaxed)\n",
    records,permutations,pair_checks,real_differences);
  printf("Real-arithmetic assessment: %llu negative floor(real) terminal deltas; source FP32 metric remains authoritative\n",real_improvements);
}
