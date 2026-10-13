// Serial translation of Won-Ki Jeong's structured GPU FIM (2016),
// modified by Sumin Hong. See LICENSE.md for the upstream MIT license.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef FLOAT
using Real = float;
constexpr Real eps = 1e-6f;
#else
using Real = double;
constexpr Real eps = 1e-16;
#endif
constexpr Real inf = 1e20;
using Clock = std::chrono::steady_clock;
static double elapsed(Clock::time_point t) {
  return std::chrono::duration<double>(Clock::now() - t).count();
}

// Preserve the source expressions, including single-precision square roots
// inside the otherwise double-precision update.
static Real arrival(Real a, Real b, Real c, Real s) {
  if (a < b) std::swap(a,b);
  if (b < c) std::swap(b,c);
  if (a < b) std::swap(a,b);
  Real ret = inf;
  if (c < inf) {
    ret = c+s;
    if (ret > b) {
      Real tmp = ((b+c) + sqrtf(2.0f*s*s-(b-c)*(b-c)))*0.5f;
      if (tmp > b) ret = tmp;
      if (ret > a) {
        tmp = (a+b+c)/3.0f + sqrtf(2.0f*(a*(b-a)+b*(c-b)+c*(a-c))+3.0f*s*s)/3.0f;
        if (tmp > a) ret = tmp;
      }
    }
  }
  return ret;
}

struct Solver {
  size_t size, n, nb, blocks, volume;
  int iterations;
  std::vector<Real> sol, temp;
  std::vector<double> speed;
  std::vector<unsigned char> converged, active, listed;
  std::vector<size_t> list;

  size_t index(size_t x, size_t y, size_t z) const {
    return ((z/4*nb+y/4)*nb+x/4)*64 + z%4*16+y%4*4+x%4;
  }
  Solver(size_t s, int it, size_t type, bool verbose)
      : size(s), n((s+3)/4*4), nb(n/4), blocks(nb*nb*nb),
        volume(n*n*n), iterations(it), sol(volume,inf), temp(volume,inf),
        speed(type == 1 ? volume : 0), converged(volume,1),
        active(blocks,0), listed(blocks,0) {
    // Constant map is represented by its exact constant rather than allocating
    // another gigabyte. Egg-carton speeds keep upstream evaluation order.
    const double pi = 3.141592653589793238462643383;
    if (type == 1) {
      for (size_t z=0; z<n; ++z)
        for (size_t y=0; y<n; ++y)
          for (size_t x=0; x<n; ++x)
            speed[index(x,y,z)] = 6+5*sin((x*pi)/size*2)*sin((y*pi)/size*2)*sin((z*pi)/size*2);
    }
    sol[0]=temp[0]=0;
    active[0]=listed[0]=1;
    list.push_back(0);
    if (verbose) {
      printf("%zu %zu %zu\nLoading seed volume...\n",n,n,n);
      printf("0 is Selected bt source \n0,0,0 is Seed Block \n");
    }
  }

  // Snapshot halo and simultaneous local Jacobi updates reproduce both CUDA
  // barriers; writing one voxel at a time in place would change the algorithm.
  void update(size_t block, const std::vector<Real>& in,
              std::vector<Real>& out, int count) {
    Real tile[6][6][6] = {};
    Real next[64], previous[64];
    const size_t bx=block%nb*4, by=block/nb%nb*4, bz=block/(nb*nb)*4;
    for (int z=0; z<6; ++z)
      for (int y=0; y<6; ++y)
        for (int x=0; x<6; ++x) {
          // Edges/corners of the halo are unused.
          if ((x==0 || x==5)+(y==0 || y==5)+(z==0 || z==5)>1) continue;
          size_t gx=std::min(n-1, size_t(std::max(0L,long(bx)+x-1)));
          size_t gy=std::min(n-1, size_t(std::max(0L,long(by)+y-1)));
          size_t gz=std::min(n-1, size_t(std::max(0L,long(bz)+z-1)));
          tile[x][y][z]=in[index(gx,gy,gz)];
        }
    for (int it=0; it<count; ++it) {
      for (int z=1; z<=4; ++z)
        for (int y=1; y<=4; ++y)
          for (int x=1; x<=4; ++x) {
            int t=(z-1)*16+(y-1)*4+x-1;
            previous[t]=tile[x][y][z];
            double f=speed.empty()?1:speed[block*64+t];
            if (f>0) f=1.0/f;
            next[t]=std::min(previous[t],arrival(
              std::min(tile[x-1][y][z],tile[x+1][y][z]),
              std::min(tile[x][y-1][z],tile[x][y+1][z]),
              std::min(tile[x][y][z-1],tile[x][y][z+1]),Real(f)));
          }
      for (int z=1; z<=4; ++z)
        for (int y=1; y<=4; ++y)
          for (int x=1; x<=4; ++x)
            tile[x][y][z]=next[(z-1)*16+(y-1)*4+x-1];
    }
    for (int t=0; t<64; ++t) {
      out[block*64+t]=next[t];
      converged[block*64+t]=(previous[t]-next[t]<eps);
    }
  }
  void reduce() {
    for (size_t b:list) {
      bool all=true;
      for (int t=0; t<64; ++t) all=all && converged[b*64+t];
      active[b]=!all;
    }
  }
  void solve() {
    printf("# of total voxels : %zu\n# of total blocks : %zu\n",volume,blocks);
    size_t rounds=0, processed=0;
    double solver_time=0, reduction_time=0, list_time=0, list2_time=0;
    auto start=Clock::now();
    while (!list.empty()) {
      ++rounds;
      processed+=list.size();
      auto t=Clock::now();
      for (size_t b:list) update(b,sol,temp,iterations);
      solver_time+=elapsed(t);
      t=Clock::now(); reduce(); reduction_time+=elapsed(t);
      t=Clock::now();
      size_t old=list.size();
      for (size_t i=0; i<old; ++i) {
        size_t b=list[i];
        if (active[b]) continue;
        // Keep upstream list-neighbor rules, including y wrap across z planes.
        size_t neighbors[6]={b<nb*nb?b:b-nb*nb,
          b+nb*nb>=blocks?b:b+nb*nb, b<nb?b:b-nb,
          b+nb>=blocks?b:b+nb, b%nb==0?b:b-1,
          (b+1)%nb==0?b:b+1};
        for (size_t neighbor:neighbors) if (!listed[neighbor]) {
          listed[neighbor]=1; list.push_back(neighbor);
        }
      }
      list_time+=elapsed(t);
      t=Clock::now();
      for (size_t i=0; i<list.size(); ++i) {
        size_t b=list[i];
        if (i<old) std::copy_n(temp.data()+b*64,64,sol.data()+b*64);
        else update(b,temp,sol,1);
      }
      solver_time+=elapsed(t);
      t=Clock::now(); reduce(); reduction_time+=elapsed(t);
      t=Clock::now(); list.clear();
      for (size_t b=0; b<blocks; ++b) {
        listed[b]=active[b];
        if (active[b]) list.push_back(b);
      }
      list2_time+=elapsed(t);
#ifdef DEBUG
      printf("Iteration : %zu\n",rounds);
#endif
    }
    double total=elapsed(start);
    printf("Eikonal solver converged after %zu iterations\n",rounds);
    printf("Total Running Time: %f (sec)\nTime for solver : %f (sec)\n",total,solver_time);
    printf("Time for reduction : %f (sec)\n",reduction_time);
    printf("Time for list update-1 (CPU) : %f (sec)\n",list_time);
    printf("Time for list update-2 (CPU) : %f (sec)\n",list2_time);
    printf("Total # of blocks processed : %zu\n",processed);
  }
  void write(const std::string& path) const {
    std::ofstream out(path,std::ios::binary);
    if (!out) throw std::runtime_error("Cannot open output file");
    out << "NRRD0001\n# Complete NRRD file format specification at:\n"
        << "# http://teem.sourceforge.net/nrrd/format.html\ntype: double\n"
        << "dimension: 3\nsizes: " << size << " " << size << " " << size
        << "\nendian: little\nencoding: raw\n\n";
    double checksum=0;
    std::vector<double> row(size);
    for (size_t z=0; z<size; ++z)
      for (size_t y=0; y<size; ++y) {
        for (size_t x=0; x<size; ++x) {
          row[x]=sol[index(x,y,z)]; checksum+=row[x];
        }
        out.write(reinterpret_cast<const char*>(row.data()),size*sizeof(double));
      }
    if (!out) throw std::runtime_error("Cannot write output file");
    printf("Checksum = %lf\n",checksum/(size*size*size));
  }
};

int main(int argc,char** argv) {
  try {
    size_t size=256,type=0;
    int iterations=10;
    bool verbose=false;
    std::string name="output.nrrd";
    for (int i=1; i<argc; ++i) {
      std::string arg=argv[i];
      if (arg=="--help" || arg=="-h") {
        printf("Usage : %s [Options]\n",argv[0]);
        printf("     -s SIZE              Volume size (cubed). [256]\n");
        printf("     -m TYPE              Initialize speeds (constant [0], egg carton [1]).\n");
        printf("     -i ITER_PER_BLOCK    Number of iterations per block. [10]\n");
        printf("     -o OUTPUT_NAME       Name of the output file. [output.nrrd]\n");
        printf("     -v                   Verbose output.\n"); return 0;
      }
      if (arg=="-v") { verbose=true; continue; }
      if (i+1>=argc) throw std::runtime_error("Missing option value");
      if (arg=="-o") name=argv[++i];
      else {
        char* end=nullptr;
        long value=std::strtol(argv[++i],&end,10);
        if (*end || value<0) throw std::runtime_error("Invalid option value");
        if (arg=="-s") size=value;
        else if (arg=="-m") type=value;
        else if (arg=="-i") {
          if (value>std::numeric_limits<int>::max()) throw std::runtime_error("Iteration count too large");
          iterations=int(value);
        } else throw std::runtime_error("Unknown option");
      }
    }
    // Upstream padding reads speeds beyond allocation for nonmultiples of 4.
    // This port safely generates the padded map and crops output to requested size.
    if (!size || size>1624 || iterations<=0) throw std::runtime_error("Invalid dimensions or iteration count");
    Solver solver(size,iterations,type,verbose);
    solver.solve(); solver.write(name);
  } catch (const std::exception& e) {
    fprintf(stderr,"%s\n",e.what()); return 1;
  }
  return 0;
}
