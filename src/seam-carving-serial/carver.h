#ifndef SERIAL_CARVER_H
#define SERIAL_CARVER_H
#include <algorithm>
#include <climits>
#include <cstdlib>
#include <vector>

struct Pixel { unsigned char r, g, b; };
struct Cost { short left, up, right; };
enum Mode { STANDARD, UPDATE, APPROX };

struct Carver {
  int w, h, current_w;
  std::vector<Pixel> pixels, swap_pixels;
  std::vector<Cost> costs, swap_costs;
  std::vector<int> M, index_map, offsets, seam;
  Carver(int width, int height, const std::vector<Pixel>& input)
      : w(width), h(height), current_w(width), pixels(input),
        swap_pixels(input.size()), costs(input.size()), swap_costs(input.size()),
        M(input.size()), index_map(input.size()), offsets(input.size()), seam(height) {}

  Pixel at(int row, int col, int width) const {
    if (row < 0 || row >= h || col < 0 || col >= width) return {0,0,0};
    return pixels[(size_t)row*w+col];
  }
  static int distance(Pixel a, Pixel b) {
    return std::abs(int(a.r)-b.r)+std::abs(int(a.g)-b.g)+std::abs(int(a.b)-b.b);
  }
  Cost cost_at(int row, int col, int width) const {
    Pixel left=at(row,col-1,width), right=at(row,col+1,width), up=at(row-1,col,width);
    int horizontal=distance(right,left);
    return {short(horizontal+distance(up,left)), short(horizontal),
            short(horizontal+distance(up,right))};
  }
  void compute_costs() {
    for(int r=0;r<h;++r) for(int c=0;c<current_w;++c)
      costs[(size_t)r*w+c]=cost_at(r,c,current_w);
  }
  void compute_M() {
    for(int c=0;c<current_w;++c)
      M[c]=std::min(int(costs[c].left),std::min(int(costs[c].up),int(costs[c].right)));
    for(int r=1;r<h;++r) for(int c=0;c<current_w;++c) {
      size_t i=(size_t)r*w+c, prev=i-w;
      int left=c ? M[prev-1]+costs[i].left : INT_MAX;
      int right=c+1<current_w ? M[prev+1]+costs[i].right : INT_MAX;
      M[i]=std::min(left,std::min(M[prev]+costs[i].up,right));
    }
  }
  int minimum(int row) const {
    int best=0;
    for(int c=1;c<current_w;++c)
      if(M[(size_t)row*w+c]<M[(size_t)row*w+best]) best=c;
    return best;
  }
  void find_seam() {
    int selected=minimum(h-1);
    seam[h-1]=selected;
    for(int r=h-2;r>=0;--r) {
      int mid=selected;
      // Use the same weighted edges as compute_M, at the fixed destination.
      // Strict comparisons retain the center, left, right tie order.
      const Cost edge=costs[(size_t)(r+1)*w+mid];
      int best=M[(size_t)r*w+mid]+edge.up;
      if(mid>0 && M[(size_t)r*w+mid-1]+edge.left<best) {
        selected=mid-1;best=M[(size_t)r*w+mid-1]+edge.left;
      }
      // CUDA tests mid != current_w, which reads outside the active row.
      // Restrict the candidate to the image's actual right boundary.
      if(mid+1<current_w && M[(size_t)r*w+mid+1]+edge.right<best) selected=mid+1;
      seam[r]=selected;
    }
  }
  void approx_setup() {
    for(int r=0;r<h-1;++r) for(int c=0;c<current_w;++c) {
      size_t i=(size_t)r*w+c;
      int best=INT_MAX, next=c;
      if(c>0) { best=cost_at(r+1,c-1,current_w).right; next=c-1; }
      int value=cost_at(r+1,c,current_w).up;
      if(value<best) {best=value; next=c;}
      if(c+1<current_w) {
        value=cost_at(r+1,c+1,current_w).left;
        if(value<best) {best=value; next=c+1;}
      }
      index_map[i]=offsets[i]=(r+1)*w+next;
      M[i]=best;
    }
    // The GPU reads an uninitialized final map entry after writing the last
    // seam row. A self-link makes that unused read defined; height one costs 0.
    for(int c=0;c<current_w;++c) {
      size_t i=(size_t)(h-1)*w+c;
      index_map[i]=offsets[i]=int(i); M[i]=0;
    }
  }
  void approx_M() {
    // Preserve the original launch hierarchy, including its partial sum for
    // some non-power-of-two heights; do not replace it with a full path sum.
    for(int step=1, rows=h/2;rows>0;step*=2,rows/=2)
      for(int block=0;block<rows;++block) {
        int r=block*2*step;
        if(r+step<h-1) for(int c=0;c<current_w;++c) {
          size_t i=(size_t)r*w+c;
          int next=offsets[i]; M[i]+=M[next]; offsets[i]=offsets[next];
        }
      }
  }
  void approx_seam() {
    int i=minimum(0);
    for(int r=0;r<h;++r) {
      seam[r]=i-r*w;
      if(r+1<h) i=index_map[i];
    }
  }
  void remove_seam() {
    for(int r=0;r<h;++r) for(int c=0;c<current_w-1;++c)
      swap_pixels[(size_t)r*w+c]=pixels[(size_t)r*w+c+(c>=seam[r])];
    pixels.swap(swap_pixels);
  }
  void update_costs() {
    for(int r=0;r<h;++r) for(int c=0;c<current_w-1;++c) {
      size_t i=(size_t)r*w+c;
      if(c>=seam[r]-2 && c<=seam[r]+1) swap_costs[i]=cost_at(r,c,current_w-1);
      else swap_costs[i]=costs[i+(c>seam[r]+1)];
    }
    costs.swap(swap_costs);
  }
  void iteration(Mode mode) {
    if(mode==STANDARD) compute_costs();
    if(mode==APPROX) {approx_setup(); approx_M(); approx_seam();}
    else {compute_M(); find_seam();}
    remove_seam();
    if(mode==UPDATE) update_costs();
    --current_w;
  }
};
#endif
