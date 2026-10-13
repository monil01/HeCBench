#define RSMT_ACCURACY
#include "main.cpp"
#include <random>

// Independent cut-enumeration Prim oracle. Recompute the complete cut each
// round; track source's active-slot tie order, and earliest selected source.
static Tree oracle(const std::vector<Point>& pins) {
    Tree out; out.points=pins; out.points.reserve(2*pins.size()); out.edges.resize(2*pins.size());
    if (pins.size()==2) { out.edges[0]={0,1}; return out; }
    if (pins.size()==3) {
        int xs[3],ys[3];
        for (int i=0;i<3;++i) {xs[i]=pins[i].x;ys[i]=pins[i].y;}
        std::sort(xs,xs+3);std::sort(ys,ys+3);
        out.points.push_back({xs[1],ys[1]});
        for (ID i=0;i<3;++i) out.edges[i]={i,3};
        return out;
    }
    for (;;) {
        int n=out.points.size();
        std::vector<int> selected{0},active;
        for (int i=1;i<n;++i) active.push_back(i);
        std::fill(out.edges.begin(),out.edges.end(),Edge{});
        for (int step=0;step<n-1;++step) {
            int weight=INT_MAX,slot=-1,parent=-1;
            for (size_t j=0;j<active.size();++j) {
                for (int p:selected) {
                    Point a=out.points[p],b=out.points[active[j]];
                    int d=std::abs(a.x-b.x)+std::abs(a.y-b.y);
                    if (d<weight) {weight=d;slot=j;parent=p;}
                }
            }
            int dest=active[slot];
            out.edges[step]={static_cast<ID>(parent),static_cast<ID>(dest)};
            selected.push_back(dest); active[slot]=active.back(); active.pop_back();
        }
        // Enumerate all edge pairs, rather than constructing adjacency lists.
        std::vector<int> partner(n-1,-1),saving(n-1,-1);
        for (int i=0;i<n-1;++i) for (int j=i+1;j<n-1;++j) {
            Edge a=out.edges[i],b=out.edges[j];
            int center=-1,othera=-1,otherb=-1;
            if (a.src==b.src) {center=a.src;othera=a.dst;otherb=b.dst;}
            else if (a.src==b.dst) {center=a.src;othera=a.dst;otherb=b.src;}
            else if (a.dst==b.src) {center=a.dst;othera=a.src;otherb=b.dst;}
            else if (a.dst==b.dst) {center=a.dst;othera=a.src;otherb=b.src;}
            if (center<0) continue;
            Point p=out.points[center],q=out.points[othera],r=out.points[otherb];
            if ((p.x==q.x && p.y==q.y) || (p.x==r.x && p.y==r.y)) continue;
            int xs[]={p.x,q.x,r.x},ys[]={p.y,q.y,r.y};
            std::sort(xs,xs+3); std::sort(ys,ys+3);
            int gain=std::abs(xs[1]-p.x)+std::abs(ys[1]-p.y);
            if (gain==0) continue;
            if (gain>saving[i] || (gain==saving[i] && j>partner[i])) {saving[i]=gain;partner[i]=j;}
            if (gain>saving[j] || (gain==saving[j] && i>partner[j])) {saving[j]=gain;partner[j]=i;}
        }
        std::vector<Point> additions;
        for (int i=0;i<n-2;++i) {
            int j=partner[i];
            if (j<=i || partner[j]!=i) continue;
            Edge a=out.edges[i],b=out.edges[j];
            int center=(a.src==b.src || a.src==b.dst) ? a.src : a.dst;
            int u=a.src==center ? a.dst : a.src,v=b.src==center ? b.dst : b.src;
            int xs[]={out.points[center].x,out.points[u].x,out.points[v].x};
            int ys[]={out.points[center].y,out.points[u].y,out.points[v].y};
            std::sort(xs,xs+3);std::sort(ys,ys+3);
            additions.push_back({xs[1],ys[1]});
        }
        if (additions.empty()) return out;
        if (out.points.size()+additions.size()>out.edges.size()) throw std::runtime_error("oracle capacity");
        for (Point p:additions) out.points.push_back(p);
    }
}
static void topology(const Tree& t,const std::vector<Point>& pins) {
    int n=t.points.size();
    if (n>int(2*pins.size())) throw std::runtime_error("point bound");
    std::vector<int> component(n);
    for (int i=0;i<n;++i) component[i]=i;
    for (size_t i=0;i<pins.size();++i)
        if (pins[i].x!=t.points[i].x || pins[i].y!=t.points[i].y) throw std::runtime_error("lost terminal");
    for (int i=0;i<n-1;++i) {
        int s=t.edges[i].src,d=t.edges[i].dst;
        if (s<0 || d<0 || s>=n || d>=n || component[s]==component[d]) throw std::runtime_error("invalid tree");
        int from=component[d],to=component[s];
        for (int& c:component) if(c==from) c=to;
    }
    for (int c:component) if(c!=component[0]) throw std::runtime_error("disconnected tree");
    for (size_t i=n-1;i<t.edges.size();++i)
        if (t.edges[i].src!=0 || t.edges[i].dst!=0) throw std::runtime_error("nonzero padding");
}
static int check(const std::vector<Point>& pins,bool compare) {
    Tree actual; actual.points=pins;actual.points.reserve(2*pins.size());actual.edges.resize(2*pins.size());
    processNet(actual); topology(actual,pins);
    if (!compare) return treeLength(actual);
    Tree expected=oracle(pins);
    int independent_length=0;
    for (size_t i=0;i+1<expected.points.size();++i) {
        Point a=expected.points[expected.edges[i].src],b=expected.points[expected.edges[i].dst];
        independent_length+=std::abs(a.x-b.x)+std::abs(a.y-b.y);
    }
    if (actual.points.size()!=expected.points.size() || treeLength(actual)!=independent_length)
        throw std::runtime_error("oracle points or wirelength mismatch");
    for (size_t i=0;i<actual.points.size();++i)
        if (actual.points[i].x!=expected.points[i].x || actual.points[i].y!=expected.points[i].y)
            throw std::runtime_error("oracle coordinate mismatch");
    for (size_t i=0;i<actual.edges.size();++i)
        if (actual.edges[i].src!=expected.edges[i].src || actual.edges[i].dst!=expected.edges[i].dst)
            throw std::runtime_error("oracle edge mismatch");
    return independent_length;
}
int main(int argc,char** argv) {
    try {
        std::mt19937 rng(19);
        long tests=0,compared=0;
        const int sizes[]={2,3,4,5,8,16,31,32,33,64,128,256};
        for (int n:sizes) for (int mode=0;mode<4;++mode) {
            std::vector<Point> p(n);
            for (int i=0;i<n;++i) {
                if(mode==0) p[i]={int(rng()%101),int(rng()%101)};
                if(mode==1) p[i]={i%7,0};
                if(mode==2) p[i]={0,0};
                if(mode==3) p[i]={i%16,i/16};
            }
            check(p,true);++tests;++compared;
        }
        for (int iter=0;iter<500;++iter) {
            int n=2+rng()%31;std::vector<Point> p(n);
            for (Point& q:p) q={int(rng()%21),int(rng()%21)};
            check(p,true);++tests;++compared;
        }
        if(argc==2) {
            auto nets=read_file(argv[1]);
            long expected_length=0,expected_pins=0;
            for(size_t i=0;i<nets.size();++i) {
                expected_length+=check(nets[i].pins,true);
                expected_pins+=nets[i].pins.size();++tests;++compared;
            }
            std::printf("standard topology checks: %zu nets\n",nets.size());
            std::printf("independent oracle total wirelength: %ld\nindependent oracle total pins: %ld\n",expected_length,expected_pins);
        }
        std::printf("PASS: %ld topology checks, %ld exact independent oracle comparisons (integer tolerance 0)\n",tests,compared);
    } catch(const std::exception& e) {std::fprintf(stderr,"FAIL: %s\n",e.what());return 1;}
}
