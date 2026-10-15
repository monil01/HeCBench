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


#include "solver.h"
#include <climits>
#include <cstring>
#include <cerrno>
#include <chrono>
[[maybe_unused]] static bool positive(const char* s,int& n) {
  char* end; errno=0;
  long v=strtol(s,&end,10);
  if(errno || !*s || *end || v<1 || v>INT_MAX) return false;
  n=(int)v; return true;
}
static bool read_cities(const char* name,std::vector<float>& x,std::vector<float>& y) {
  FILE* f=fopen(name,"r");
  if(!f) { fprintf(stderr,"could not open file %s\n",name); return false; }
  char line[512]; int cities=0; bool section=false;
  while(fgets(line,sizeof line,f)) {
    if(strncmp(line,"DIMENSION",9)==0) {
      char* colon=strchr(line,':');
      if(colon) {
        char* end; errno=0; long v=strtol(colon+1,&end,10);
        if(errno || v<100 || v>INT_MAX/16) { fclose(f); return false; }
        cities=(int)v;
      }
    }
    if(strncmp(line,"NODE_COORD_SECTION",18)==0) { section=true; break; }
  }
  if(!section || cities<100) { fclose(f); return false; }
  x.resize(cities); y.resize(cities);
  for(int i=0;i<cities;++i) {
    int id;
    if(fscanf(f,"%d %f %f",&id,&x[i],&y[i])!=3 || id!=i+1 ||
       !std::isfinite(x[i]) || !std::isfinite(y[i]) ||
       fabsf(x[i])>1000000 || fabsf(y[i])>1000000) { fclose(f); return false; }
  }
  char end[256];
  bool ok=fscanf(f,"%255s",end)==1 && strcmp(end,"EOF")==0;
  fclose(f); return ok;
}
[[maybe_unused]] static bool write_tour(FILE* f,int rep,int bid,const Tour& t) {
  size_t n=t.x.size();
  return fwrite(&rep,sizeof rep,1,f)==1 && fwrite(&bid,sizeof bid,1,f)==1 &&
    fwrite(&t.seed,sizeof t.seed,1,f)==1 && fwrite(&t.length,sizeof t.length,1,f)==1 &&
    fwrite(&t.climbs,sizeof t.climbs,1,f)==1 &&
    fwrite(t.x.data(),sizeof(float),n,f)==n && fwrite(t.y.data(),sizeof(float),n,f)==n;
}
#ifndef TSP_TEST
int main(int argc,char** argv) {
  printf("2-opt TSP serial code v2.3\n");
  printf("Copyright (c) 2014-2020, Texas State University. All rights reserved.\n");
  int restarts,repeat;
  if(argc!=4 || !positive(argv[2],restarts) || !positive(argv[3],repeat)) {
    fprintf(stderr,"arguments: <input_file> <restart_count> <repeat> (positive integers)\n");
    return 1;
  }
  std::vector<float> x,y;
  if(!read_cities(argv[1],x,y)) { fprintf(stderr,"invalid coordinate input\n"); return 1; }
  int cities=(int)x.size(),dim=best_thread_count(cities);
  printf("configuration: %d cities, %d restarts, %s input\n",cities,restarts,argv[1]);
  printf("number of logical lanes per team: %d\n",dim);
  FILE* capture=nullptr;
  if(const char* path=getenv("TSP_CAPTURE")) {
    capture=fopen(path,"wb");
    if(!capture) return 2;
    int header[3]={cities,restarts,repeat};
    if(fwrite(header,sizeof(int),3,capture)!=3) return 2;
  }
  std::vector<TeamWorkspace> teams;
  teams.reserve(restarts);
  for(int bid=0;bid<restarts;++bid) teams.emplace_back(cities,dim);
  int best=INT_MAX,climbs=0;
  double ktime=0;
  for(int rep=0;rep<repeat;++rep) {
    // Original target updates upload unchanged host initial values each call.
    best=INT_MAX; climbs=0;
    auto start=std::chrono::steady_clock::now();
    for(int bid=0;bid<restarts;++bid) {
      solve_into(x,y,bid,dim,teams[bid]);
      climbs+=teams[bid].tour.climbs;
      if(teams[bid].tour.length<best) best=teams[bid].tour.length;
    }
    auto end=std::chrono::steady_clock::now();
    if(rep>0) ktime+=std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
    if(capture)
      for(int bid=0;bid<restarts;++bid)
        if(!write_tour(capture,rep,bid,teams[bid].tour)) return 2;
  }
  if(capture && fclose(capture)!=0) return 2;
  long long moves=1LL*climbs*(cities-2)*(cities-1)/2;
  printf("Average kernel time: %.4f s\n",ktime*1e-9f/repeat);
  printf("%.3f Gmoves/s\n",moves*repeat/ktime);
  printf("Best found tour length is %d with %d climbers\n",best,climbs);
  printf("%s\n",best<38000 && best>=35002 ? "PASS" : "FAIL");
  return 0;
}
#endif
