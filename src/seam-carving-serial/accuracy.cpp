// Independent nonnegative shortest-path oracle, rather than another row DP.
#include "carver.h"
#include <cstdio>
#include <queue>
#include <utility>
#include <functional>
#define STBI_NO_SIMD
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

static long long checks=0;
static void equal(int actual,int expected,const char *stage) {
  ++checks;
  if(actual!=expected) {
    std::fprintf(stderr,"FAIL %s: %d != %d\n",stage,actual,expected); std::exit(1);
  }
}
// Flattened RGB component formula, independently computed from the image.
static Cost reference_cost(const Carver& a,int row,int col) {
  int values[3][3]={};
  int rr[3]={row,row,row-1}, cc[3]={col-1,col+1,col};
  for(int j=0;j<3;++j) if(rr[j]>=0 && cc[j]>=0 && cc[j]<a.current_w) {
    Pixel p=a.pixels[(size_t)rr[j]*a.w+cc[j]];
    values[j][0]=p.r; values[j][1]=p.g; values[j][2]=p.b;
  }
  int sums[3]={};
  for(int k=0;k<3;++k) {
    int horizontal=std::abs(values[1][k]-values[0][k]);
    sums[0]+=horizontal+std::abs(values[2][k]-values[0][k]);
    sums[1]+=horizontal;
    sums[2]+=horizontal+std::abs(values[2][k]-values[1][k]);
  }
  return {short(sums[0]),short(sums[1]),short(sums[2])};
}

static void run_case(int w,int h,std::vector<Pixel> image,Mode mode,int count,
                     bool check_bmp=false) {
  Carver a(w,h,image);
  if(mode==UPDATE) a.compute_costs();
  for(int iteration=0;iteration<count;++iteration) {
    int cw=a.current_w;
    std::vector<Cost> costs((size_t)cw*h);
    for(int r=0;r<h;++r) for(int c=0;c<cw;++c)
      costs[(size_t)r*cw+c]=reference_cost(a,r,c);
    std::vector<int> expected((size_t)cw*h,INT_MAX), path(h);
    if(mode!=APPROX) {
      if(mode==STANDARD) a.compute_costs();
      for(int r=0;r<h;++r) for(int c=0;c<cw;++c) {
        Cost x=a.costs[(size_t)r*w+c], y=costs[(size_t)r*cw+c];
        equal(x.left,y.left,"left cost"); equal(x.up,y.up,"up cost"); equal(x.right,y.right,"right cost");
      }
      // Super-source connects to row zero; Dijkstra relaxes forward edges.
      using Entry=std::pair<int,int>;
      std::priority_queue<Entry,std::vector<Entry>,std::greater<Entry>> queue;
      for(int c=0;c<cw;++c) {
        Cost x=costs[c]; int v=std::min({int(x.left),int(x.up),int(x.right)});
        expected[c]=v; queue.push({v,c});
      }
      while(!queue.empty()) {
        Entry node=queue.top(); queue.pop();
        int id=node.second, r=id/cw, c=id%cw;
        if(node.first!=expected[id] || r+1==h) continue;
        for(int next=std::max(0,c-1);next<=std::min(cw-1,c+1);++next) {
          int dest=(r+1)*cw+next; Cost edge=costs[dest];
          int weight=next==c ? edge.up : next>c ? edge.left : edge.right;
          int value=node.first+weight;
          if(value<expected[dest]) {expected[dest]=value; queue.push({value,dest});}
        }
      }
      a.compute_M();
      for(int r=0;r<h;++r) for(int c=0;c<cw;++c)
        equal(a.M[(size_t)r*w+c],expected[(size_t)r*cw+c],"Dijkstra distance");
      int end=0;
      for(int c=1;c<cw;++c) if(expected[(size_t)(h-1)*cw+c]<expected[(size_t)(h-1)*cw+end]) end=c;
      path[h-1]=end;
      // Independent graph distances plus destination edge weights determine
      // the optimal predecessor; stable order is center, left, right.
      for(int r=h-2;r>=0;--r) {
        int center=path[r+1], best=center;
        Cost edge=costs[(size_t)(r+1)*cw+center];
        auto score=[&](int candidate) {
          return expected[(size_t)r*cw+candidate]+(candidate<center?edge.left:candidate==center?edge.up:edge.right);
        };
        for(int candidate : {center-1,center+1})
          if(candidate>=0 && candidate<cw && score(candidate)<score(best)) best=candidate;
        path[r]=best;
      }
      a.find_seam();
    } else {
      // Enumerate greedy paths directly: no pointer jumping or reduction.
      std::vector<int> next((size_t)cw*h), score(cw,0);
      for(int r=0;r<h-1;++r) for(int c=0;c<cw;++c) {
        int best=INT_MAX, chosen=c;
        for(int candidate=std::max(0,c-1);candidate<=std::min(cw-1,c+1);++candidate) {
          Cost edge=costs[(size_t)(r+1)*cw+candidate];
          int value=candidate<c ? edge.right : candidate==c ? edge.up : edge.left;
          if(value<best) {best=value; chosen=candidate;}
        }
        next[(size_t)r*cw+c]=chosen;
        expected[(size_t)r*cw+c]=best;
      }
      int coverage=1; while(coverage<=h/2) coverage*=2;
      coverage=std::min(coverage,h-1);
      for(int start=0;start<cw;++start) {
        int c=start;
        for(int r=0;r<coverage;++r) {score[start]+=expected[(size_t)r*cw+c]; c=next[(size_t)r*cw+c];}
      }
      int start=0; for(int c=1;c<cw;++c) if(score[c]<score[start]) start=c;
      path[0]=start;
      for(int r=1;r<h;++r) path[r]=next[(size_t)(r-1)*cw+path[r-1]];
      a.approx_setup();
      for(int r=0;r<h-1;++r) for(int c=0;c<cw;++c) {
        equal(a.index_map[(size_t)r*w+c],(r+1)*w+next[(size_t)r*cw+c],"greedy successor");
        equal(a.M[(size_t)r*w+c],expected[(size_t)r*cw+c],"greedy edge");
      }
      a.approx_M();
      for(int c=0;c<cw;++c) equal(a.M[c],score[c],"direct path sum");
      a.approx_seam();
    }
    for(int r=0;r<h;++r) equal(a.seam[r],path[r],"seam");
    auto before=a.pixels;
    a.remove_seam();
    for(int r=0;r<h;++r) {
      int output=0;
      for(int c=0;c<cw;++c) if(c!=path[r]) {
        Pixel expected_pixel=before[(size_t)r*w+c], actual=a.pixels[(size_t)r*w+output++];
        equal(actual.r,expected_pixel.r,"remove red"); equal(actual.g,expected_pixel.g,"remove green"); equal(actual.b,expected_pixel.b,"remove blue");
      }
    }
    if(mode==UPDATE) a.update_costs();
    --a.current_w;
    if(mode==UPDATE) for(int r=0;r<h;++r) for(int c=0;c<a.current_w;++c) {
      Cost x=a.costs[(size_t)r*w+c], y=reference_cost(a,r,c);
      equal(x.left,y.left,"updated left"); equal(x.up,y.up,"updated up"); equal(x.right,y.right,"updated right");
    }
  }
  if(check_bmp) {
    int ow,oh,n; unsigned char *bmp=stbi_load("resized.bmp",&ow,&oh,&n,3);
    if(!bmp) {std::fprintf(stderr,"FAIL missing standard output\n"); std::exit(1);}
    equal(ow,w-count,"BMP width"); equal(oh,h,"BMP height"); equal(n,3,"BMP components");
    for(int r=0;r<h;++r) for(int c=0;c<ow;++c) {
      Pixel p=a.pixels[(size_t)r*w+c]; size_t i=3*((size_t)r*ow+c);
      equal(bmp[i],p.r,"BMP red"); equal(bmp[i+1],p.g,"BMP green"); equal(bmp[i+2],p.b,"BMP blue");
    }
    stbi_image_free(bmp);
  }
}

int main(int argc,char **argv) {
  for(int w : {2,3,7,33}) for(int h : {1,2,3,5,6,7,8,9,17})
    for(int fixture=0;fixture<3;++fixture) {
      std::vector<Pixel> image((size_t)w*h);
      for(size_t i=0;i<image.size();++i)
        image[i]= fixture==0 ? Pixel{0,0,0} : fixture==1 ? Pixel{255,255,255} : Pixel{(unsigned char)(i*37+11),(unsigned char)(i*73+7),(unsigned char)(i*19+31)};
      for(Mode mode : {STANDARD,UPDATE,APPROX}) run_case(w,h,image,mode,w-1);
    }
  if(argc>1) {
    int w,h,n; unsigned char *rgb=stbi_load(argv[1],&w,&h,&n,3);
    if(!rgb || n!=3) return 1;
    std::vector<Pixel> image((size_t)w*h);
    for(size_t i=0;i<image.size();++i) image[i]={rgb[3*i],rgb[3*i+1],rgb[3*i+2]};
    stbi_image_free(rgb);
    for(Mode mode : {STANDARD,UPDATE,APPROX}) run_case(w,h,image,mode,100,mode==UPDATE);
  }
  std::printf("PASS independent Dijkstra/RGB/greedy/removal/BMP oracle: %lld exact integer checks\n",checks);
}
