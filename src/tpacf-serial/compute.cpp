// Derived from the University of Illinois/NCSA TPACF implementation.
// See LICENSE for the original copyright and redistribution terms.
#include "args.h"
#include "kernel.h"
#include <array>
#include <vector>
#include <string>
#include <cstdlib>
#include <chrono>

namespace {
constexpr int tile = 16384;
struct Point { double x, y, z; };
using Histogram = std::array<long long, NUMBINS>;
double bounds[NUMBINS-1];
using Clock = std::chrono::steady_clock;
double seconds(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double>(b-a).count();
}
std::vector<Point> read(const char *name, int n) {
  FILE *f = fopen(name, "r");
  if (!f) { fprintf(stderr, "Unable to open data file %s for reading\n", name); exit(1); }
  std::vector<Point> points;
  points.reserve(n);
  char line[256];
  while (static_cast<int>(points.size()) < n && fgets(line, sizeof(line), f)) {
    if (line[0] == '#') continue;
    float ra, dec;
    Point p;
    int fields = sscanf(line, "%f %f %lf %lf %lf", &ra, &dec, &p.x, &p.y, &p.z);
    if (fields < 2) { fprintf(stderr, "Malformed catalog %s\n", name); fclose(f); exit(1); }
    if (fields != 5) {
      double rarad = M_PI/180.0 * ra, decrad = M_PI/180.0 * dec;
      double cd = cos(decrad);
      p = {cos(rarad)*cd, sin(rarad)*cd, sin(decrad)};
    }
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
      fprintf(stderr, "Nonfinite catalog %s\n", name); fclose(f); exit(1);
    }
    points.push_back(p);
  }
  fclose(f);
  if (static_cast<int>(points.size()) != n) {
    fprintf(stderr, "Short catalog %s: wanted %d, read %zu\n", name, n, points.size()); exit(1);
  }
  return points;
}
int bin(double dot) {
  // Preserve the CUDA waterfall, including sentinel boundary 30 and offset.
  for (int k=30; k>=0; --k) if (dot < bounds[k]) return k+1;
  return 0;
}
int pairBin(const Point &a, const Point &b) {
  return bin(a.x*b.x + a.y*b.y + a.z*b.z);
}
int padded(int n) { return n + (tile - n%tile)%tile; }
void symmetric(const std::vector<Point> &p, const std::vector<int> &owner,
               std::vector<Histogram> &h) {
  int n = static_cast<int>(p.size());
  for (int i=0; i<n; ++i) {
    auto &row = h[owner[i]];
    // CUDA histogram rows belong to the smaller endpoint's jackknife.
    for (int j=i+1; j<n; ++j) ++row[pairBin(p[i], p[j])];
    // Diagonal and upper triangle are represented by sentinel bin 31.
    // Only rows inside the current 16384-point tile are sent to histogram.
    row[31] += i%tile + 1;
    row[bin(0.0)] += padded(n)-n;
  }
}
}

void writeBoundaries(double *b) {
  for (int k=0; k<NUMBINS-1; ++k) bounds[k]=b[k];
}
void doComputeSerial(char *dataName, char *randomName, int nr, int nd, int nq,
                     int njk, int *sizes, int nBins, int zeroBin,
                     long long **DDs, long long **DRs, long long **RRs) {
  std::vector<int> owner(nd);
  int offset=0;
  for (int k=0; k<njk; ++k) for (int j=0; j<sizes[k]; ++j) owner[offset++]=k;
  std::vector<Histogram> dd(njk), dr(njk*nr), rr(nr);
  auto t0=Clock::now();
  auto data=read(dataName, nd);
  auto t1=Clock::now();
  symmetric(data, owner, dd);
  auto t2=Clock::now();
  double io=seconds(t0,t1), td=seconds(t1,t2), tr=0, tx=0;
  for (int r=0; r<nr; ++r) {
    std::string name=std::string(randomName)+"."+std::to_string(r+1);
    t0=Clock::now(); auto random=read(name.c_str(), nq); t1=Clock::now();
    for (int i=0; i<nd; ++i) {
      auto &row=dr[r*njk+owner[i]];
      for (int j=0; j<nq; ++j) ++row[pairBin(data[i],random[j])];
      row[bin(0.0)] += padded(nq)-nq;
    }
    t2=Clock::now();
    std::vector<int> randomOwner(nq,0);
    std::vector<Histogram> rh(1);
    symmetric(random,randomOwner,rh); rr[r]=rh[0];
    auto t3=Clock::now();
    io+=seconds(t0,t1); tx+=seconds(t1,t2); tr+=seconds(t2,t3);
  }
  // Preserve source corrections exactly, even for unequal catalog sizes:
  // source DD correction uses random padding and zeroBin's first sentinel.
  long long pad=padded(nq)-nq;
  for (int r=0; r<nr; ++r) {
    rr[r][zeroBin]-=pad*nq;
    for (int k=0; k<njk; ++k) dr[r*njk+k][zeroBin]-=pad*sizes[k];
  }
  for (int k=0; k<njk; ++k) dd[k][zeroBin]-=pad*sizes[k];
  *DDs=static_cast<long long*>(calloc(nBins*njk,sizeof(long long)));
  *DRs=static_cast<long long*>(calloc(static_cast<size_t>(nBins)*njk*nr,sizeof(long long)));
  *RRs=static_cast<long long*>(calloc(static_cast<size_t>(nBins)*nr,sizeof(long long)));
  if (!*DDs || (nr && (!*DRs || !*RRs))) { fprintf(stderr,"Allocation failure\n"); exit(1); }
  for (int k=0; k<njk; ++k) for (int b=0; b<nBins; ++b) (*DDs)[k*nBins+b]=dd[k][b];
  for (int r=0; r<nr; ++r) for (int b=0; b<nBins; ++b) {
    (*RRs)[r*nBins+b]=rr[r][b];
    for (int k=0; k<njk; ++k) (*DRs)[(r*njk+k)*nBins+b]=dr[r*njk+k][b];
  }
  printf("================================================\n");
  printf("Time to compute DD: %.4f sec\n",td);
  printf("Time to compute RRS: %.4f sec\n",tr);
  printf("Time to compute DRS: %.4f sec\n",tx);
  printf("Time to load data files: %.4f sec\n",io);
  printf("Time to compute DD, RRS, & DRS: %.4f sec\n",td+tr+tx);
  printf("TOTAL time (DD+RRS+DRS+IO): %.4f sec\n",td+tr+tx+io);
  printf("================================================\n");
}

void compileHistograms(long long *ds, long long *xs, long long *rs,
                       long long ***DD, long long ***DR, long long ***RR, options *a) {
  *DD=static_cast<long long**>(calloc(a->njk+1,sizeof(long long*)));
  *DR=static_cast<long long**>(calloc(a->njk+1,sizeof(long long*)));
  *RR=static_cast<long long**>(calloc(1,sizeof(long long*)));
  for (int k=0; k<=a->njk; ++k) {
    (*DD)[k]=static_cast<long long*>(calloc(NUMBINS,sizeof(long long)));
    (*DR)[k]=static_cast<long long*>(calloc(NUMBINS,sizeof(long long)));
  }
  (*RR)[0]=static_cast<long long*>(calloc(NUMBINS,sizeof(long long)));
  for (int b=0; b<NUMBINS; ++b) {
    for (int k=0; k<a->njk; ++k) (*DD)[0][b]+=ds[k*NUMBINS+b];
    for (int r=0; r<a->random_count; ++r) {
      (*RR)[0][b]+=rs[r*NUMBINS+b];
      for (int k=0; k<a->njk; ++k) (*DR)[0][b]+=xs[(r*a->njk+k)*NUMBINS+b];
    }
    for (int k=1; k<=a->njk; ++k) {
      (*DD)[k][b]=(*DD)[0][b]-ds[(k-1)*NUMBINS+b];
      (*DR)[k][b]=(*DR)[0][b];
      for (int r=0; r<a->random_count; ++r) (*DR)[k][b]-=xs[(r*a->njk+k-1)*NUMBINS+b];
    }
  }
}
