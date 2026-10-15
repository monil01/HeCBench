// Independent FIFO graph-distance mathematics, never production replacement.
#include "bfs.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
static uint64_t checks=0;
static void require(bool b,const char*s){++checks;if(!b)throw std::runtime_error(s);}
struct QueueResult {std::vector<int> distance;int depth=0;int reachable=0;};
static QueueResult queue_math(const Graph&g){
  int n=g.nodes.size();QueueResult r;r.distance.assign(n,-1);std::vector<int> fifo(n);int head=0,tail=1;fifo[0]=0;r.distance[0]=0;
  while(head<tail){int u=fifo[head++];const Node&a=g.nodes[u];
    for(int e=a.starting;e<a.starting+a.no_of_edges;++e){int v=g.edges[e];if(r.distance[v]==-1){r.distance[v]=r.distance[u]+1;r.depth=std::max(r.depth,r.distance[v]);fifo[tail++]=v;}}
  }
  r.reachable=tail;std::vector<char>witness(n,0);witness[0]=1;
  for(int u=0;u<n;++u){require(r.distance[u]>=-1&&r.distance[u]<n,"distance range");if(r.distance[u]<0)continue;
    for(int e=g.nodes[u].starting;e<g.nodes[u].starting+g.nodes[u].no_of_edges;++e){int v=g.edges[e];
      require(r.distance[v]>=0,"reachability closure");require(r.distance[v]<=r.distance[u]+1,"directed edge distance inequality");
      if(r.distance[v]==r.distance[u]+1)witness[v]=1;}
  }
  for(int i=0;i<n;++i)require(r.distance[i]<0||witness[i],"every reachable non-source has previous-level edge witness");
  require(r.distance[0]==0,"forced source zero");return r;
}
struct State {
  std::vector<char>mask,update,visited;std::vector<int>cost;
  explicit State(int n):mask(n,0),update(n,0),visited(n,0),cost(n,-1){mask[0]=visited[0]=1;cost[0]=0;}
};
static void expected_state(const State&s,const QueueResult&r,int level,bool expanded){
  for(size_t i=0;i<s.cost.size();++i){int d=r.distance[i];
    bool seen=d>=0&&d<=level+1,old=d>=0&&d<=level;
    char active=expanded?0:char(d==level+1),pending=expanded?char(d==level+1):0;
    require(s.mask[i]==active,"all frontier lanes exactly next distance level");
    require(s.update[i]==pending,"all pending frontier flags exact");
    require(s.visited[i]==char(expanded?old:seen),"visited deferred to promotion barrier");
    require(s.cost[i]==(seen?d:-1),"all integer distances/undiscovered sentinel exact");
  }
}
static void test_graph(Graph&g){
  QueueResult r=queue_math(g);int n=g.nodes.size();State s(n);
  for(int level=0;level<=r.depth;++level){
    bfs_expand(n,g.nodes.data(),g.edges.data(),s.mask.data(),s.update.data(),s.visited.data(),s.cost.data());expected_state(s,r,level,true);
    char stop=bfs_promote(n,s.mask.data(),s.update.data(),s.visited.data());expected_state(s,r,level,false);require(bool(stop)==(level<r.depth),"termination includes final empty-next pass");
  }
  State cpu(n);run_bfs_cpu(n,g.nodes.data(),g.edges.size(),g.edges.data(),cpu.mask.data(),cpu.update.data(),cpu.visited.data(),cpu.cost.data());
  for(int i=0;i<n;++i){require(cpu.cost[i]==s.cost[i],"original CPU complete costs");require(cpu.mask[i]==s.mask[i],"CPU final frontier");require(cpu.update[i]==s.update[i],"CPU final pending");require(cpu.visited[i]==s.visited[i],"CPU complete reachability");}
}
static Graph edges(int n,const std::vector<int>&from,const std::vector<int>&to){
  Graph g;g.nodes.resize(n);for(int u=0;u<n;++u){g.nodes[u].starting=g.edges.size();g.nodes[u].no_of_edges=0;
    for(size_t e=0;e<from.size();++e)if(from[e]==u){g.edges.push_back(to[e]);++g.nodes[u].no_of_edges;}}
  return g;
}
static void fixtures(){
  for(int n:{1,2,3,7,31,32,33,255,256,257,513,1025}){
    std::vector<int>from,to;
    for(int i=0;i<n;++i){from.push_back(i);to.push_back(i);if(i+1<n){from.push_back(i);to.push_back(i+1);}}
    Graph chain=edges(n,from,to);test_graph(chain);
    from.clear();to.clear();for(int i=1;i<n;++i){from.push_back(0);to.push_back(i);from.push_back(i);to.push_back(0);}
    Graph star=edges(n,from,to);test_graph(star);
  }
  Graph diamond=edges(8,{0,0,0,1,1,2,2,3,4,6,7},{1,2,1,3,4,3,4,4,2,7,6});test_graph(diamond);
  // Out-of-order/overlapping row ranges and unreferenced records are permitted
  // by original format checker, not forcibly rewritten into a generic CSR.
  Graph odd;odd.nodes={{2,2},{0,2},{4,0},{1,2},{4,1}};odd.edges={2,3,1,1,4};test_graph(odd);
  Graph single=edges(1,{},{});test_graph(single); // kernel API; CLI rejects E0 as source.
  std::printf("known chains/stars/cycles/diamonds/duplicates/disconnected/selfloops/overlappingranges/emptyAPI/tails, every phase/vertex/CPU/queue invariant PASS\n");
}
static void read(std::ifstream&in,void*p,size_t bytes){in.read(static_cast<char*>(p),bytes);require(bool(in),"complete trace read");}
static void info(const Graph&g,const QueueResult&r){
  uint64_t n=g.nodes.size(),e=g.edges.size();uint64_t bytes=40+8*n+4*e+(uint64_t(r.depth)+2)*(40+7*n);
  std::printf("graph vertices=%llu edge_records=%llu file_source=%d forced_source=0 reachable=%d unreachable=%llu maximum_distance=%d physical_levels=%d complete_capture_bytes=%llu\n",(unsigned long long)n,(unsigned long long)e,g.file_source,r.reachable,(unsigned long long)(n-r.reachable),r.depth,r.depth+1,(unsigned long long)bytes);
  require(bytes<1900000000ULL,"full lossless capture fits owned2GB budget; otherwise approval required");
}
static void trace(const char*prefix,Graph&g){
  QueueResult r=queue_math(g);info(g,r);int n=g.nodes.size(),e=g.edges.size();
  std::ifstream graph(std::string(prefix)+".graph",std::ios::binary);require(bool(graph),"actual graph capture exists");uint64_t h[5];read(graph,h,sizeof(h));
  require(h[0]==0x42465347524150ULL&&h[1]==uint64_t(n)&&h[2]==uint64_t(e)&&h[3]==uint64_t(int64_t(g.file_source))&&h[4]==0,"actual graph dimensions/source override");
  std::vector<Node>nodes(n);std::vector<int>edges(e);read(graph,nodes.data(),n*sizeof(Node));read(graph,edges.data(),size_t(e)*4);
  for(int i=0;i<n;++i){require(nodes[i].starting==g.nodes[i].starting,"every actual node offset");require(nodes[i].no_of_edges==g.nodes[i].no_of_edges,"every actual node degree");}
  for(int i=0;i<e;++i)require(edges[i]==g.edges[i],"every actual edge id and order");
  char extra;require(!graph.read(&extra,1),"exact graphEOF");
  State actual(n);
  for(int level=-1;level<=r.depth;++level){
    std::ifstream in(std::string(prefix)+"."+std::to_string(level)+".state",std::ios::binary);require(bool(in),"every actual source level exists");read(in,h,sizeof(h));
    require(h[0]==0x42465353544154ULL&&h[1]==uint64_t(int64_t(level))&&h[2]==uint64_t(n)&&h[3]==uint64_t(level<r.depth)&&h[4]==4,"actual level/stop/full fields");
    read(in,actual.mask.data(),n);read(in,actual.update.data(),n);read(in,actual.visited.data(),n);read(in,actual.cost.data(),size_t(n)*4);require(!in.read(&extra,1),"exact levelEOF");
    if(level==-1){for(int i=0;i<n;++i){require(actual.mask[i]==char(i==0),"actual initial frontier");require(actual.update[i]==0,"actual initial pending");require(actual.visited[i]==char(i==0),"actual initial visited");require(actual.cost[i]==(i==0?0:-1),"actual initial costs");}}
    else expected_state(actual,r,level,false);
  }
  std::ifstream beyond(std::string(prefix)+"."+std::to_string(r.depth+1)+".state");require(!beyond,"no extra physical BFS levels");
  State cpu(n);run_bfs_cpu(n,g.nodes.data(),e,g.edges.data(),cpu.mask.data(),cpu.update.data(),cpu.visited.data(),cpu.cost.data());
  for(int i=0;i<n;++i){require(cpu.cost[i]==actual.cost[i],"full actual original CPU cost replay");require(cpu.visited[i]==actual.visited[i],"full actual CPU visited replay");require(cpu.mask[i]==actual.mask[i]&&cpu.update[i]==actual.update[i],"full actual CPU final frontier replay");}
  std::printf("ALL actual graph +every level frontier/pending/visited/cost +source CPU +independent FIFO distances/edgewitness/closure PASS\n");
}
int main(int argc,char**argv)try{
  if(argc==1||(argc==2&&std::string(argv[1])=="--fixtures"))fixtures();
  else if(argc==3&&std::string(argv[1])=="--info"){Graph g=read_graph(argv[2]);auto r=queue_math(g);info(g,r);}
  else if(argc==4&&std::string(argv[1])=="--trace"){Graph g=read_graph(argv[3]);trace(argv[2],g);}
  else throw std::invalid_argument("accuracy [--fixtures|--info graph|--trace prefix graph]");
  std::printf("checks=%llu PASS\n",(unsigned long long)checks);return 0;
}catch(const std::exception&e){std::fprintf(stderr,"accuracy FAIL: %s checks=%llu\n",e.what(),(unsigned long long)checks);return 1;}
