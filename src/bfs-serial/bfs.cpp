// Original BFS driver/source-zero override/reset semantics, Jianbin Fang2011.
#include "bfs.h"
#include "capture.h"
#include <cstdio>
#include <stdexcept>
int main(int argc,char**argv)try{
  if(argc!=2){std::fprintf(stderr,"Usage: %s <input_file>\n",argv[0]);return 1;}
  std::printf("Reading File\n");Graph g=read_graph(argv[1]);
  int N=g.nodes.size(),E=g.edges.size(),source=0;
  std::vector<char>mask(N,0),update(N,0),visited(N,0);
  std::vector<int>cost(N,-1),reference(N,-1);
  mask[source]=visited[source]=1;cost[source]=reference[source]=0;
  bfs_capture_graph(g);
  std::printf("run bfs (#nodes = %d) on device\n",N);
  run_bfs_gpu(N,g.nodes.data(),E,g.edges.data(),mask.data(),update.data(),visited.data(),cost.data());
  std::printf("run bfs (#nodes = %d) on host (cpu) \n",N);
  // Original physical reset of ALL masks before source CPU reference.
  for(int i=0;i<N;++i){mask[i]=0;update[i]=0;visited[i]=0;}
  source=0;mask[source]=1;visited[source]=1;
  run_bfs_cpu(N,g.nodes.data(),E,g.edges.data(),mask.data(),update.data(),visited.data(),reference.data());
  bool passed=true;for(int i=0;i<N;++i)if(cost[i]!=reference[i])passed=false;
  std::puts(passed?"PASS":"FAIL");return passed?0:1;
}catch(const std::exception&e){std::fprintf(stderr,"BFS error: %s\n",e.what());return 1;}
