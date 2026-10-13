#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <getopt.h>
#include <iomanip>
#include <iostream>
#include <map>
#include <queue>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

struct Graph {
  int n = 0, m = 0;
  std::vector<int> r, c, f;
  std::vector<std::string> ids;
};

static Graph parse(const std::string &path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("Error opening graph file.");
  Graph g;
  std::string line;
  if (path.find(".graph") != std::string::npos) {
    bool header = false;
    int row = 0;
    while (std::getline(in, line)) {
      if (!line.empty() && line[0] == '%') continue;
      std::istringstream s(line);
      if (!header) {
        int format = 0;
        if (!(s >> g.n >> g.m) || g.n < 1 || g.m < 0)
          throw std::runtime_error("Invalid METIS header.");
        if (s >> format) {
          std::string extra;
          if (format != 0 || s >> extra)
            throw std::runtime_error("Error: Weighted graphs are not yet supported.");
        }
        g.r.push_back(0);
        header = true;
      } else {
        if (row >= g.n) throw std::runtime_error("Too many METIS rows.");
        int v;
        while (s >> v) {
          if (v < 1 || v > g.n || v-1 == row)
            throw std::runtime_error("Invalid METIS neighbor or self edge.");
          g.f.push_back(row); g.c.push_back(v-1);
        }
        g.r.push_back(static_cast<int>(g.c.size()));
        ++row;
      }
    }
    if (!header || row != g.n || g.c.size() != 2ULL*g.m)
      throw std::runtime_error("Incomplete METIS graph.");
  } else if (path.find(".txt") != std::string::npos ||
             path.find(".edge") != std::string::npos) {
    std::set<std::string> names;
    std::vector<std::pair<std::string,std::string>> input;
    while (std::getline(in, line)) {
      if (!line.empty() && (line[0] == '%' || line[0] == '#')) continue;
      std::istringstream s(line);
      std::string a,b,extra;
      if (!(s >> a >> b) || s >> extra)
        throw std::runtime_error("Warning: Found a row that does not represent an edge or comment.");
      if (a == b) throw std::runtime_error("Error: self edge! Graphs with self-edges aren't supported.");
      names.insert(a); names.insert(b); input.emplace_back(a,b);
    }
    g.ids.assign(names.begin(), names.end());
    g.n = static_cast<int>(g.ids.size()); g.m = static_cast<int>(input.size());
    std::map<std::string,int> ids;
    for (int i=0; i<g.n; ++i) ids[g.ids[i]]=i;
    std::vector<std::pair<int,int>> edges;
    for (const auto &e : input) {
      int a=ids.at(e.first), b=ids.at(e.second);
      edges.emplace_back(a,b); edges.emplace_back(b,a);
    }
    std::sort(edges.begin(),edges.end());
    g.r.assign(g.n+1,0);
    for (const auto &e : edges) {
      ++g.r[e.first+1]; g.f.push_back(e.first); g.c.push_back(e.second);
    }
    for (int i=0; i<g.n; ++i) g.r[i+1]+=g.r[i];
  } else throw std::runtime_error("Error: Unsupported file type.");
  if (!g.n) throw std::runtime_error("Empty graph.");
  return g;
}

// Original CUDA bitonic diameter sampling and hybrid switch, serialized.
static void bitonic(std::array<int,512> &a) {
  for (int k=2; k<=512; k<<=1)
    for (int j=k>>1; j; j>>=1)
      for (int i=0; i<512; ++i) {
        int other=i^j;
        if (other>i && (((i&k)==0 && a[i]>a[other]) ||
                        ((i&k)!=0 && a[i]<a[other]))) std::swap(a[i],a[other]);
      }
}

static std::vector<float> successor(const Graph &g, const std::vector<int> &sources,
                                    double &kernel_seconds) {
  std::vector<float> bc(g.n,0),delta(g.n);
  std::vector<int> d(g.n),q,q2,stack,endpoints;
  std::vector<unsigned long long> sigma(g.n);
  std::array<int,512> diameters;
  diameters.fill(INT_MAX);
  bool hybrid=false;
  auto kernel_start=std::chrono::steady_clock::now();
  for (size_t index=0; index<sources.size(); ++index) {
    int source=sources[index];
    std::fill(d.begin(),d.end(),INT_MAX);
    std::fill(sigma.begin(),sigma.end(),0);
    std::fill(delta.begin(),delta.end(),0);
    d[source]=0; sigma[source]=1;
    q.assign(1,source); stack=q; endpoints={0,1};
    int depth=0;
    while (!q.empty()) {
      q2.clear();
      auto edge = [&](int v,int w) {
        if (d[w]==INT_MAX) { d[w]=d[v]+1; q2.push_back(w); }
        if (d[w]==d[v]+1) sigma[w]+=sigma[v];
      };
      if (hybrid && q.size()>512) {
        for (size_t e=0; e<g.c.size(); ++e)
          if (d[g.f[e]]==depth) edge(g.f[e],g.c[e]);
      } else {
        for (int v:q) for (int e=g.r[v]; e<g.r[v+1]; ++e) edge(v,g.c[e]);
      }
      if (q2.empty()) break;
      stack.insert(stack.end(),q2.begin(),q2.end());
      endpoints.push_back(static_cast<int>(stack.size()));
      q.swap(q2); ++depth;
    }
    if (index<512) diameters[index]=depth;
    for (int level=depth-1; level>0; --level) {
      if (hybrid && endpoints[level+1]-endpoints[level]>512) {
        for (size_t e=0; e<g.c.size(); ++e) {
          int w=g.f[e],v=g.c[e];
          if (d[w]==level && d[v]==level+1)
            delta[w]+=(sigma[w]/static_cast<float>(sigma[v]))*(1.0f+delta[v]);
        }
      } else {
        for (int k=endpoints[level]; k<endpoints[level+1]; ++k) {
          int w=stack[k]; float sum=0,sw=static_cast<float>(sigma[w]);
          for (int e=g.r[w]; e<g.r[w+1]; ++e) {
            int v=g.c[e];
            if (d[v]==d[w]+1) sum+=(sw/static_cast<float>(sigma[v]))*(1.0f+delta[v]);
          }
          delta[w]=sum;
        }
      }
    }
    for (int v=0; v<g.n; ++v) bc[v]+=delta[v];
    // GPU scheduling is replaced by deterministic ascending source order.
    if (index+1==1024) {
      bitonic(diameters);
      int log2n=0,temp=g.n;
      while (temp>>=1) ++log2n;
      hybrid=diameters[256]<4*log2n;
    }
  }
  kernel_seconds=std::chrono::duration<double>(
      std::chrono::steady_clock::now()-kernel_start).count();
  return bc;
}

// Independent source CPU implementation: FIFO BFS, reverse predecessor updates.
// It does not call the production successor routine or reuse its scratch state.
static std::vector<float> predecessor(const Graph &g,const std::vector<int> &sources) {
  std::vector<float> bc(g.n,0);
  for (int source:sources) {
    std::queue<int> q;
    std::vector<int> d(g.n,INT_MAX),stack;
    std::vector<unsigned long long> sigma(g.n,0);
    std::vector<float> delta(g.n,0);
    d[source]=0; sigma[source]=1; q.push(source);
    while (!q.empty()) {
      int v=q.front(); q.pop(); stack.push_back(v);
      for (int e=g.r[v]; e<g.r[v+1]; ++e) {
        int w=g.c[e];
        if (d[w]==INT_MAX) { q.push(w); d[w]=d[v]+1; }
        if (d[w]==d[v]+1) sigma[w]+=sigma[v];
      }
    }
    while (!stack.empty()) {
      int w=stack.back(); stack.pop_back();
      for (int e=g.r[w]; e<g.r[w+1]; ++e) {
        int v=g.c[e];
        if (d[v]==d[w]-1)
          delta[v]+=(sigma[v]/static_cast<float>(sigma[w]))*(1+delta[w]);
      }
      if (w!=source) bc[w]+=delta[w];
    }
  }
  for (float &v:bc) v/=2.0f;
  return bc;
}

int main(int argc,char **argv) {
  try {
    const char *infile=nullptr,*scorefile=nullptr;
    bool verify=false,printscores=false,approx=false;
    int k=256,c;
    const option options[]={{"device",required_argument,nullptr,'d'},
      {"help",no_argument,nullptr,'h'},{"infile",required_argument,nullptr,'i'},
      {"approx",required_argument,nullptr,'k'},{"printscores",optional_argument,nullptr,'p'},
      {"verify",no_argument,nullptr,'v'},{nullptr,0,nullptr,0}};
    while ((c=getopt_long(argc,argv,"hi:k:p::v",options,nullptr))!=-1) {
      switch(c) {
        case 'h': std::cout<<"Usage: "<<argv[0]<<" -i <input graph file> [-v verify serial calculation] [-p <output file> print BC scores]\n"; return 0;
        case 'i': infile=optarg; break;
        case 'k': approx=true; k=std::atoi(optarg); break;
        case 'p': printscores=true; scorefile=optarg; break;
        case 'v': verify=true; break;
        default: throw std::runtime_error("Fatal error parsing command line arguments. Terminating.");
      }
    }
    if (!infile) throw std::runtime_error("Command line error: Input graph file is required. Use the -i switch.");
    Graph g=parse(infile);
    std::cout<<"Number of nodes: "<<g.n<<"\nNumber of edges: "<<g.m<<std::endl;
    std::vector<int> sources;
    if (approx) {
      if (k>g.n || k<1) k=g.n;
      std::set<int> selected;
      // Preserve the original unseeded C rand() stream and sorted selection.
      while (selected.size()<static_cast<size_t>(k)) selected.insert(std::rand()%g.n);
      sources.assign(selected.begin(),selected.end());
    } else for (int i=0; i<g.n; ++i) sources.push_back(i);
    using Clock=std::chrono::steady_clock;
    std::vector<float> expected;
    float cpu_time=0;
    if (verify) {
      auto t=Clock::now(); expected=predecessor(g,sources);
      cpu_time=std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-t).count();
    }
    auto start=Clock::now();
    double kernel_seconds=0;
    auto result=successor(g,sources,kernel_seconds);
    // Source GPU wrapper normalizes after its kernel timing, inside total timing.
    for (float &v:result) v/=2.0f;
    auto stop=Clock::now();
    float serial_time=std::chrono::duration_cast<std::chrono::microseconds>(stop-start).count();
    std::cout<<"Kernel execution time "<<kernel_seconds<<" (s)\n";
    bool passed=true;
    if (verify) {
      double error=0,maximum=0;
      for (int i=0; i<g.n; ++i) {
        double diff=std::fabs(expected[i]-result[i]);
        error+=diff*diff; maximum=std::max(maximum,diff);
        if (!std::isfinite(result[i]) || !std::isfinite(expected[i]) ||
            diff>1e-3*std::max(1.0,std::fabs(static_cast<double>(expected[i])))) passed=false;
      }
      std::cout<<"RMS Error: "<<std::sqrt(error/static_cast<float>(g.n))<<"\nMaximum error: "<<maximum<<'\n';
    }
    if (printscores) {
      std::ofstream file;
      if (scorefile) { file.open(scorefile); if (!file) throw std::runtime_error("Error opening output file."); }
      std::ostream &out=scorefile ? file : std::cout;
      for (int i=0; i<g.n; ++i) out<<(g.ids.empty()?std::to_string(i):g.ids[i])<<' '<<result[i]<<'\n';
    }
    std::cout<<std::setprecision(9);
    if (verify) std::cout<<"Time for CPU execution: "<<cpu_time/1.0e6<<" s\n";
    std::cout<<"Time for serial execution: "<<serial_time/1.0e6<<" s\n";
    if (!passed) { std::cerr<<"FAIL: accuracy tolerance exceeded\n"; return 1; }
    return 0;
  } catch (const std::exception &e) { std::cerr<<e.what()<<'\n'; return 1; }
}
