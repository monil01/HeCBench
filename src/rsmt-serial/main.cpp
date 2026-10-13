// SFP serial translation. Copyright 2019-2022 Texas State University.
// See COPYRIGHT for redistribution terms and original authors.
#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using ID = short;
using ctype = int;
static const int MaxPins = 256;
static const int Tie = 2 * MaxPins;
struct Point { ctype x, y; };
struct Edge { ID src = 0, dst = 0; };
struct Net { std::vector<Point> pins; int original = 0; };
struct Tree { std::vector<Point> points; std::vector<Edge> edges; };
static int distance(Point a, Point b) {
    return std::abs(a.x-b.x) + std::abs(a.y-b.y);
}
static int median(int a, int b, int c) {
    return std::max(std::min(a,b), std::min(std::max(a,b),c));
}
static std::vector<Net> read_file(const char* path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open input file!");
    std::string line, a, b;
    int number = 0;
    auto next = [&]() {
        if (!std::getline(in,line)) throw std::runtime_error("Unexpected end of input");
        ++number;
        return std::istringstream(line);
    };
    int gx, gy, layers;
    auto s = next();
    if (!(s >> a >> gx >> gy >> layers) || a != "grid" || gx<1 || gy<1 || layers<1)
        throw std::runtime_error("Invalid grid");
    const char* first[] = {"vertical","horizontal","minimum","minimum","via"};
    const char* second[] = {"capacity","capacity","width","spacing","spacing"};
    for (int row=0; row<5; ++row) {
        s=next();
        if (!(s>>a>>b) || a!=first[row] || b!=second[row])
            throw std::runtime_error("Invalid grid layer metadata");
        for (int l=0; l<layers; ++l) {
            int value;
            if (!(s>>value) || value<(row==2 ? 1 : 0))
                throw std::runtime_error("Invalid layer value");
        }
    }
    int llx,lly,tw,th;
    s=next();
    if (!(s>>llx>>lly>>tw>>th) || tw<1 || th<1 ||
        1LL*gx*tw>INT_MAX || 1LL*gy*th>INT_MAX)
        throw std::runtime_error("Invalid tile metadata");
    do { s=next(); } while (line.empty());
    int count;
    if (!(s>>a>>b>>count) || a!="num" || b!="net" || count<1)
        throw std::runtime_error("Invalid net count");
    std::vector<Net> nets(count);
    for (Net& net:nets) {
        int id,width;
        s=next();
        if (!(s>>a>>id>>net.original>>width) || id<0 || net.original<2 || width<1)
            throw std::runtime_error("Invalid net header at line " + std::to_string(number));
        for (int j=0; j<net.original; ++j) {
            Point p; int layer;
            s=next();
            if (!(s>>p.x>>p.y>>layer) || layer<1 || layer>layers)
                throw std::runtime_error("Invalid pin");
            // Preserve the source's upper-edge clamping, including below-ll coordinates.
            if (!(p.x>=llx && p.x<gx*tw)) p.x=gx*tw-1;
            if (!(p.y>=lly && p.y<gy*th)) p.y=gy*th-1;
            if (p.x<0 || p.y<0 || p.x>=INT_MAX/(MaxPins*4) || p.y>=INT_MAX/(MaxPins*4))
                throw std::runtime_error("x or y out of bounds");
            if (j<MaxPins) net.pins.push_back(p);
        }
    }
    return nets; // Source also ignores the trailing capacity-adjustment section.
}

static void buildMST(Tree& t) {
    int n=t.points.size(), left=n-1;
    std::vector<int> dist(left,INT_MAX);
    std::vector<ID> source(left,0), destin(left);
    for (int j=0;j<left;++j) destin[j]=j+1;
    ID src=0;
    std::fill(t.edges.begin(),t.edges.end(),Edge{});
    for (int count=0;count<n-1;++count) {
        int best=INT_MAX;
        for (int j=0;j<left;++j) {
            int d=distance(t.points[src],t.points[destin[j]]);
            if (dist[j]>d) { dist[j]=d; source[j]=src; }
            best=std::min(best,dist[j]*Tie+j);
        }
        int j=best%Tie;
        if (j>=left) throw std::runtime_error("MST encoded distance overflow");
        src=destin[j];
        t.edges[count]={source[j],src};
        --left;
        dist[j]=dist[left]; source[j]=source[left]; destin[j]=destin[left];
    }
}
static bool insertSteinerPoints(Tree& t) {
    const int top=t.points.size();
    std::vector<std::vector<int>> adj(top);
    std::vector<int> dist(top-1,-1);
    for (int e=0;e<top-1;++e) {
        Edge edge=t.edges[e];
        if (distance(t.points[edge.src],t.points[edge.dst])!=0) {
            adj[edge.src].push_back(e); adj[edge.dst].push_back(e);
        }
    }
    for (int s=0;s<top;++s) {
        for (size_t j=0;j<adj[s].size();++j) {
            int e1=adj[s][j]; Edge a=t.edges[e1];
            Point p=t.points[s], q=t.points[a.src==s ? a.dst : a.src];
            for (size_t k=j+1;k<adj[s].size();++k) {
                int e2=adj[s][k]; Edge b=t.edges[e2];
                Point r=t.points[b.src==s ? b.dst : b.src];
                Point st{median(p.x,q.x,r.x),median(p.y,q.y,r.y)};
                int rd=distance(st,p);
                if (rd>0) {
                    dist[e1]=std::max(dist[e1],rd*Tie+e2);
                    dist[e2]=std::max(dist[e2],rd*Tie+e1);
                }
            }
        }
    }
    bool updated=false;
    // Ballots append in ascending lane/edge order; all candidates use the old MST.
    for (int e1=0;e1<top-2;++e1) {
        if (dist[e1]<=0) continue;
        int e2=dist[e1]%Tie;
        if (e2<=e1 || dist[e2]%Tie!=e1) continue;
        Point p=t.points[t.edges[e1].src],q=t.points[t.edges[e1].dst];
        Point r=t.points[t.edges[e2].src];
        if ((r.x==p.x && r.y==p.y) || (r.x==q.x && r.y==q.y))
            r=t.points[t.edges[e2].dst];
        if (t.points.size()>=t.edges.size()) throw std::runtime_error("Steiner point capacity exceeded");
        t.points.push_back({median(p.x,q.x,r.x),median(p.y,q.y,r.y)});
        updated=true;
    }
    return updated;
}
static void processNet(Tree& t) {
    const int n=t.points.size();
    if (n==2) t.edges[0]={0,1};
    else if (n==3) {
        Point a=t.points[0],b=t.points[1],c=t.points[2];
        t.points.push_back({median(a.x,b.x,c.x),median(a.y,b.y,c.y)});
        for (ID j=0;j<3;++j) t.edges[j]={j,3};
    } else {
        do { buildMST(t); } while (insertSteinerPoints(t));
    }
}
static int treeLength(const Tree& t) {
    int len=0;
    for (size_t j=0;j+1<t.edges.size();++j)
        len+=distance(t.points[t.edges[j].src],t.points[t.edges[j].dst]);
    return len;
}

#ifndef RSMT_ACCURACY
int main(int argc,char** argv) {
    std::printf("A Simple, Fast, and GPU-friendly Steiner-Tree Heuristic\n");
    std::printf("Copyright 2019-2022 Texas State University\n\n");
    if (argc!=2) { std::printf("Usage: %s file_name \n",argv[0]); return 1; }
    try {
        std::printf("reading input file: %s\n",argv[1]);
        auto nets=read_file(argv[1]);
        int hipin=0,trunc=0;
        long total_pin=0,total_len=0;
        std::vector<Tree> trees(nets.size());
        std::vector<size_t> worklist;
        worklist.reserve(nets.size());
        for (size_t i=0;i<nets.size();++i) {
            int n=nets[i].pins.size();
            hipin=std::max(hipin,n); trunc+=(nets[i].original>n); total_pin+=n;
            trees[i].points.reserve(2*n); trees[i].edges.resize(2*n);
        }
        std::printf("number of nets: %zu\nmax pins per net: %d\ntruncated nets: %d\n",nets.size(),hipin,trunc);
        std::printf("processing nets on serial CPU\n");
        auto start=std::chrono::steady_clock::now();
        for (size_t i=0;i<nets.size();++i) {
            Tree& t=trees[i];
            std::fill(t.edges.begin(),t.edges.end(),Edge{});
            t.points=nets[i].pins;
            if (t.points.size()<=32) processNet(t);
            else worklist.push_back(i);
        }
        for (size_t i:worklist) processNet(trees[i]);
        double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        std::printf("compute time: %.6f s\nthroughput: %.f nets/sec\n",elapsed,nets.size()/elapsed);
        for (const Tree& t:trees) total_len+=treeLength(t);
        std::printf("total wirelength: %ld\ntotal pins: %ld\n",total_len,total_pin);
    } catch (const std::exception& e) { std::fprintf(stderr,"ERROR: %s\n",e.what()); return 1; }
    return 0;
}
#endif
