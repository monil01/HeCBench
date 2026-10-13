// Serial translation of MM-CSF (see LICENSE and ../mmcsf-cuda).
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using Index = size_t;
struct Entry { std::array<Index,4> i{}; float v = 0; };
struct Tensor { int n = 0; std::array<Index,4> dims{}; std::vector<Entry> e; };
struct Options {
  Index R=32, mode=0, w=4, s=1, b=128, f=99999999, h=1, l=1, g=512;
  bool verbose=false;
  std::string input, output, p="012", q="120", r="201";
};
struct CSF {
  std::array<int,4> order{};
  std::vector<Entry> e;
  std::array<std::vector<Index>,3> ptr, idx;
  std::vector<Index> parent;
};
using Matrices = std::array<std::vector<float>,4>;
using Clock = std::chrono::steady_clock;
static double seconds(Clock::time_point a) {
  return std::chrono::duration<double>(Clock::now()-a).count();
}
static Options options(int argc, char **argv) {
  Options o;
  for(int k=1;k<argc;++k) {
    if(argv[k][0]!='-') break; // original positional-argument behavior
    char flag=argv[k][1];
    if(++k>=argc) throw std::runtime_error("option requires a value");
    std::string v=argv[k];
    if(flag=='i') o.input=v;
    else if(flag=='o') o.output=v;
    else if(flag=='p') o.p=v;
    else if(flag=='q') o.q=v;
    else if(flag=='r') o.r=v;
    else {
      char *end=nullptr;
      unsigned long long x=std::strtoull(v.c_str(),&end,10);
      if(v.empty() || v[0]=='-' || *end) throw std::runtime_error("invalid numeric option");
      switch(flag) {
        case 'R': o.R=x; break; case 'm': o.mode=x; break;
        case 'w': o.w=x; break; case 's': o.s=x; break;
        case 'b': o.b=x; break; case 'f': o.f=x; break;
        case 'h': o.h=x; break; case 'l': o.l=x; break;
        case 'g': o.g=x; break; case 'v': o.verbose=(x==1); break;
        default: throw std::runtime_error("unknown option");
      }
    }
  }
  if(o.input.empty() || !o.R || !o.w || !o.s || !o.f)
    throw std::runtime_error("provide -i input and positive rank/fiber parameters");
  if(o.w>o.b/32 || o.s>o.b/32)
    throw std::runtime_error("warpPerFbr (-w) or fbrPerWarp (-s) cannot be higher than threadblock size! hint: increase -b!");
  if((o.w&(o.w-1)) || (o.s&(o.s-1)))
    throw std::runtime_error("-w and -s must be powers of two, as required by source index shifts");
  return o;
}
static Tensor load(const Options &o) {
  std::ifstream in(o.input);
  if(!in) throw std::runtime_error("File "+o.input+" does not exist!");
  Tensor t;
  if(!(in>>t.n) || (t.n!=3 && t.n!=4)) throw std::runtime_error("Supported tensor dimension is 3 or 4.");
  for(int m=0;m<t.n;++m)
    if(!(in>>t.dims[m]) || !t.dims[m]) throw std::runtime_error("invalid dimensions");
  std::string line;
  std::getline(in,line);
  while(std::getline(in,line)) {
    if(line.find_first_not_of(" \t\r")==std::string::npos) continue;
    std::istringstream row(line);
    Entry e;
    for(int m=0;m<t.n;++m) {
      Index x;
      if(!(row>>x) || !x || x>t.dims[m]) throw std::runtime_error("invalid tensor index");
      e.i[m]=x-1;
    }
    if(!(row>>e.v) || !std::isfinite(e.v)) throw std::runtime_error("invalid tensor value");
    t.e.push_back(e);
  }
  if(o.mode>=Index(t.n)) throw std::runtime_error("Mode cannot be larger than tensor dimension.");
  return t;
}
// Dimension-length ordering, with the source's numeric-mode tie breaking.
static std::array<int,4> ordering(const Tensor &t,int mode,const Options &o) {
  std::array<int,4> order{};
  std::array<Index,4> lengths{};
  std::array<bool,4> taken{};
  order[0]=mode; taken[mode]=true;
  for(int m=0;m<t.n;++m) lengths[m]=t.dims[(m+mode)%t.n];
  for(int i=1;i<t.n;++i) for(int j=i+1;j<t.n;++j)
    if(lengths[i]>lengths[j]) std::swap(lengths[i],lengths[j]);
  for(int m=1;m<t.n;++m)
    for(int j=0;j<t.n;++j) if(!taken[j] && t.dims[j]==lengths[m]) {
      order[m]=j; taken[j]=true; break;
    }
  if(o.verbose) {
    std::cout<<"mode ordering: ";
    for(int m=0;m<t.n;++m) std::cout<<order[m]<<" ";
    std::cout<<std::endl;
  }
  return order;
}
static void sort_entries(std::vector<Entry> &e,const std::array<int,4> &o,int n) {
  std::stable_sort(e.begin(),e.end(),[&](const Entry &a,const Entry &b) {
    for(int m=0;m<n-1;++m) if(a.i[o[m]]!=b.i[o[m]]) return a.i[o[m]]<b.i[o[m]];
    return false;
  });
}
// Prefix compression with safe terminal pointers. The source divides the
// innermost fibers at -f and the 4D super-fibers after 128 nonzeros.
static void compress(CSF &c,int n,Index threshold,bool tiled) {
  Index lastStart=0, superStart=0;
  for(Index x=0;x<c.e.size();++x) {
    bool split=false;
    for(int level=0;level<n-1;++level) {
      split = split || x==0 || c.e[x].i[c.order[level]]!=c.e[x-1].i[c.order[level]];
      if(level==n-2 && x-lastStart>=threshold) split=true;
      bool innerBoundary=x==0 || c.e[x].i[c.order[n-2]]!=c.e[x-1].i[c.order[n-2]] || x-lastStart>=threshold;
      if(tiled && n==4 && level==1 && innerBoundary && x-superStart>=128) split=true;
      if(split) {
        c.idx[level].push_back(c.e[x].i[c.order[level]]);
        c.ptr[level].push_back(level==n-2 ? x : c.idx[level+1].size());
        if(level==n-2) lastStart=x;
        if(level==1) superStart=x;
      }
    }
  }
  for(int level=0;level<n-1;++level)
    c.ptr[level].push_back(level==n-2 ? c.e.size() : c.idx[level+1].size());
}
static void map_parents(CSF &c) {
  c.parent.resize(c.idx[1].size());
  for(Index slc=0;slc<c.idx[0].size();++slc)
    for(Index f=c.ptr[0][slc];f<c.ptr[0][slc+1];++f) c.parent[f]=c.idx[0][slc];
}
// Execute the reuse statistics and decrement decisions before the source's
// unconditional `mode = 2`. Maps replace its unsafe dense binary search.
static std::array<CSF,4> partition(const Tensor &t,const std::array<CSF,4> &all,
                                  int redundant,const Options &o,const std::array<int,4> &initialOrder) {
  using Key=std::pair<Index,Index>;
  std::array<std::map<Key,Index>,4> counts;
  std::array<std::vector<Index>,4> sliceCounts;
  int shortMode=0,longMode=-1;
  std::array<std::array<bool,4>,4> same{};
  for(int m=0;m<t.n;++m) {
    sliceCounts[m].resize(t.dims[m]);
    if(m!=redundant) for(const Entry &e:t.e) {
      ++counts[m][{e.i[m],e.i[all[m].order[1]]}];
      ++sliceCounts[m][e.i[m]];
    }
    for(int j=0;j<m;++j) if(all[m].order[1]==all[j].order[0] && all[m].order[0]==all[j].order[1]) {
      same[j][m]=true;
      shortMode=t.dims[j]<=t.dims[m]?j:m;
      longMode=shortMode==j?m:j;
      break;
    }
  }
  std::array<CSF,4> tile;
  for(int m=0;m<t.n;++m) tile[m].order=all[m].order;
  int shortest=t.dims[initialOrder[0]]<=t.dims[initialOrder[1]]?initialOrder[0]:initialOrder[1];
  for(const Entry &e:t.e) {
    std::array<Index,4> nnz{};
    for(int m=0;m<t.n;++m) {
      int reuse=-1;
      for(int j=m-1;j>=0;--j) if(same[j][m]) { reuse=j; break; }
      nnz[m]=reuse>=0?nnz[reuse]:counts[m].at({e.i[m],e.i[all[m].order[1]]});
    }
    int selected=shortest;
    for(int m=0;m<t.n;++m) {
      Index other=0;
      for(int j=0;j<t.n;++j) if(j!=m) other=std::max(other,nnz[j]);
      if(nnz[m]>=o.h*other) {
        selected=m;
        for(int j=m+1;j<t.n;++j) if(same[m][j]) { selected=shortMode; break; }
        break;
      }
    }
    for(int j=0;j<t.n;++j) {
      bool decrement=selected==shortMode ? j!=shortMode && j!=longMode : j!=redundant && j!=selected;
      if(decrement) --counts[j].at({e.i[j],e.i[all[j].order[1]]});
    }
    selected=2; // authoritative util.h:1162, even after the reuse decision
    tile[selected].e.push_back(e);
  }
  return tile;
}
// All seven kernel variants reduce to these nested CSF traversals. Keep the
// workId striding/reduction groups; each rank has its own float accumulator.
static void contract(const CSF &c,int n,int target,Index R,Index w,Index s,const Matrices &u,
                     std::vector<float> &out) {
  int a=c.order[0], b=c.order[1], d=c.order[n-1];
  if(target==a) {
    for(Index base=0;base<c.idx[1].size();base+=s)
      for(Index r=0;r<R;++r) for(Index work=0;work<w;++work) {
        float group=0;
        for(Index f=base;f<std::min(base+s,c.idx[1].size());++f) {
          float sum=0;
          if(n==3) {
            for(Index x=c.ptr[1][f]+work;x<c.ptr[1][f+1];x+=w)
              sum+=c.e[x].v*u[d][c.e[x].i[d]*R+r];
          } else {
            int middle=c.order[2];
            for(Index inner=c.ptr[1][f]+work;inner<c.ptr[1][f+1];inner+=w) {
              float fiber=0;
              for(Index x=c.ptr[2][inner];x<c.ptr[2][inner+1];++x)
                fiber+=c.e[x].v*u[d][c.e[x].i[d]*R+r];
              sum+=fiber*u[middle][c.idx[2][inner]*R+r];
            }
          }
          group+=sum*u[b][c.idx[1][f]*R+r];
          bool sliceEnd=f+1==c.parent.size() || c.parent[f]!=c.parent[f+1];
          bool groupEnd=f+1==std::min(base+s,c.idx[1].size());
          if(sliceEnd || groupEnd) { out[c.parent[f]*R+r]+=group; group=0; }
        }
      }
    return;
  }
  for(Index f=0;f<c.idx[1].size();++f) {
    Index ia=c.parent[f], ib=c.idx[1][f];
    for(Index r=0;r<R;++r) for(Index work=0;work<w;++work) {
      float sum=0;
      Index begin=c.ptr[1][f], end=c.ptr[1][f+1];
      if(n==3) {
        if(target==d) {
          float factor=u[a][ia*R+r]*u[b][ib*R+r];
          for(Index x=begin+work;x<end;x+=w) out[c.e[x].i[d]*R+r]+=c.e[x].v*factor;
        } else {
          for(Index x=begin+work;x<end;x+=w) sum+=c.e[x].v*u[d][c.e[x].i[d]*R+r];
          if(target==a) out[ia*R+r]+=sum*u[b][ib*R+r];
          else out[ib*R+r]+=sum*u[a][ia*R+r];
        }
      } else {
        int middle=c.order[2];
        float factor=u[a][ia*R+r]*u[b][ib*R+r];
        for(Index inner=begin+work;inner<end;inner+=w) {
          Index ic=c.idx[2][inner];
          float fiber=0;
          for(Index x=c.ptr[2][inner];x<c.ptr[2][inner+1];++x) {
            if(target==d) out[c.e[x].i[d]*R+r]+=c.e[x].v*u[middle][ic*R+r]*factor;
            else fiber+=c.e[x].v*u[d][c.e[x].i[d]*R+r];
          }
          if(target==middle) out[ic*R+r]+=fiber*u[a][ia*R+r]*u[b][ib*R+r];
          else if(target!=d) sum+=fiber*u[middle][ic*R+r];
        }
        if(target==a) out[ia*R+r]+=sum*u[b][ib*R+r];
        else if(target==b) out[ib*R+r]+=sum*u[a][ia*R+r];
      }
    }
  }
}
// Independent COO equation (source CPU reference), no CSF/reuse traversal.
static std::vector<float> coo(const Tensor &t,int mode,Index R) {
  std::vector<float> out(t.dims[mode]*R,0);
  for(const Entry &e:t.e) for(Index r=0;r<R;++r) {
    float v=e.v;
    for(int m=1;m<t.n;++m) v*=float((mode+m)%t.n)+0.5f;
    out[e.i[mode]*R+r]+=v;
  }
  return out;
}
static bool check(const std::vector<float> &got,const std::vector<float> &expected,Index R,bool quiet=false) {
  Index mismatch=0; float maxdiff=0;
  for(Index x=0;x<got.size();++x) {
    float diff=std::fabs(got[x]-expected[x]);
    if(!std::isfinite(got[x]) || diff>0.1f) {
      if(!quiet && mismatch<5 && x%R==0)
        std::cout<<"mismatch at ("<<x/R<<","<<x%R<<") got: "<<got[x]<<" exp: "<<expected[x]<<". "<<std::endl;
      ++mismatch; maxdiff=std::max(maxdiff,diff);
    }
  }
  if(!quiet) {
    if(!mismatch) std::cout<<"PASS!"<<std::endl;
    else std::cout<<mismatch<<" mismatches found at "<<0.1f<<" precision. \nMaximum diff "<<maxdiff<<". "<<std::endl;
  }
  return !mismatch;
}
static void print_matrix(const std::vector<float> &u,Index rows,Index R) {
  std::cout<<rows<<" x "<<R<<" matrix"<<std::endl<<std::fixed;
  for(Index i=0;i<std::min(Index(3),rows);++i) {
    for(Index r=0;r<std::min(Index(3),R);++r) std::cout<<std::setprecision(2)<<u[i*R+r]<<"\t";
    std::cout<<std::endl;
  }
}
int main(int argc,char **argv) {
  try {
    Options o=options(argc,argv);
    std::printf("\nStarting MTTKRP..\n");
    Tensor t=load(o);
    auto initialOrder=ordering(t,int(o.mode),o);
    auto start=Clock::now();
    sort_entries(t.e,initialOrder,t.n);
    std::printf("Sort time : %.3f sec \n",seconds(start));
    o.mode=0; // source check_opt resets the requested mode
    Matrices u;
    for(int m=0;m<t.n;++m) { srand48(123L); u[m].assign(t.dims[m]*o.R,float(m)+0.5f); }
    std::array<CSF,4> all;
    int redundant=-1;
    for(int m=0;m<t.n;++m) {
      all[m].order=ordering(t,m,o);
      for(int j=0;j<m;++j) if(all[m].order[1]==all[j].order[0] && all[m].order[0]==all[j].order[1]) redundant=m;
      if(m!=redundant) {
        sort_entries(t.e,all[m].order,t.n); // original shared COO arrays
        all[m].e=t.e;
        compress(all[m],t.n,99999999,false);
      }
    }
    start=Clock::now();
    auto tile=partition(t,all,redundant,o,initialOrder);
    std::printf("mm_partition & populate - time: %.3f sec \n",seconds(start));
    start=Clock::now();
    for(int m=0;m<t.n;++m) if(!tile[m].e.empty()) {
      sort_entries(tile[m].e,tile[m].order,t.n);
      compress(tile[m],t.n,o.f,true);
      map_parents(tile[m]);
    }
    std::printf("Sort,createCSF,createFbrIND - time: %.3f sec \n",seconds(start));
    std::printf("Starting MM-CSF on a CPU\n");
    // Audit captures every mode outside the timed region, without changing
    // the original host result (only the final device mode was copied back).
    bool audit=std::getenv("MMCSF_VERIFY_ALL")!=nullptr;
    std::array<std::vector<float>,4> results;
    start=Clock::now();
    for(int mode=0;mode<t.n;++mode) {
      if(mode) std::fill(u[mode-1].begin(),u[mode-1].end(),float(mode-1)+0.5f);
      std::fill(u[mode].begin(),u[mode].end(),0);
      for(int m=0;m<t.n;++m) if(!tile[m].e.empty()) {
        int position=0;
        while(tile[m].order[position]!=mode) ++position;
        const char *label=position==0?"Slc":position==t.n-1?"nnz":position==t.n-2?"Fbr":"FbrS";
        std::cout<<"Run the implemention: "<<label<<" atomics\n";
        contract(tile[m],t.n,mode,o.R,o.w,o.s,u,u[mode]);
      }
      if(audit) results[mode]=u[mode];
    }
    Index slc=0,super=0,fiber=0,nnz=0;
    for(int m=0;m<t.n;++m) if(!tile[m].e.empty()) {
      slc+=tile[m].idx[0].size(); super+=tile[m].ptr[1].size();
      fiber+=tile[m].ptr[t.n-2].size(); nnz+=tile[m].e.size();
    }
    std::cout<<"Resource usage: \n nSlc:"<<slc;
    if(t.n==4) std::cout<<", nSFibers:"<<super;
    std::cout<<", nFibers:"<<fiber<<", nnz:"<<nnz<<std::endl;
    std::printf("Total CPU time: %.3f sec \n",seconds(start));
    if(!o.output.empty()) {
      std::printf("Save results to a file\n");
      std::ofstream out(o.output);
      if(!out) throw std::runtime_error("cannot open output");
      out<<t.dims[0]<<" x "<<o.R<<" matrix\n"<<std::fixed<<std::setprecision(2);
      for(Index i=0;i<t.dims[0];++i) {
        for(Index r=0;r<o.R;++r) out<<u[0][i*o.R+r]<<"\t";
        out<<"\n";
      }
    }
    int mode=t.n-1;
    print_matrix(u[mode],t.dims[mode],o.R);
    std::printf("Correctness check with COO on mode %d.\n",mode);
    auto reference=coo(t,mode,o.R);
    print_matrix(reference,t.dims[mode],o.R);
    bool pass=check(u[mode],reference,o.R);
    if(audit) {
      for(int m=0;m<t.n;++m) {
        bool ok=m==mode ? pass : check(results[m],coo(t,m,o.R),o.R,true);
        std::cerr<<"Independent COO mode "<<m<<": "<<(ok?"PASS":"FAIL")<<" (absolute tolerance 0.1)\n";
        pass=pass && ok;
      }
    }
    if(const char *path=std::getenv("MMCSF_AUDIT_DUMP")) {
      if(!audit) throw std::runtime_error("MMCSF_AUDIT_DUMP requires MMCSF_VERIFY_ALL");
      std::ofstream dump(path);
      if(!dump) throw std::runtime_error("cannot open audit dump");
      dump<<std::setprecision(9);
      for(int m=0;m<t.n;++m) for(Index i=0;i<t.dims[m];++i)
        for(Index r=0;r<o.R;++r) dump<<m<<" "<<i<<" "<<r<<" "<<results[m][i*o.R+r]<<"\n";
    }
    return pass?0:1;
  } catch(const std::exception &e) { std::cerr<<e.what()<<"\n"; return 1; }
}
