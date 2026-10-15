#include "kernel.h"
#include "source_cpu.h"
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "reference.h"

static std::uint64_t checks = 0, failures = 0, rows_checked = 0;
static long double max_abs = 0, max_mass = 0;
static void require(bool ok, const char* what) {
  ++checks;
  if (!ok && failures++ < 8) std::fprintf(stderr, "FAIL %s at check %llu\n", what,
                                           (unsigned long long)checks);
}
static bool exact(float a, float b) { return std::memcmp(&a, &b, sizeof(a)) == 0; }

// Independent ideal: long-double log-sum-exp, not source FP32 lane reductions.
// Source per-component atol1e-4 + FLT_EPSILON*abs(expected) is unchanged.
// Additional probability-mass invariant uses runbook default1e-3, fixed a priori.
static void math_row(const float* x, const float* y, int c) {
  long double maximum = x[0], sum = 0, mass = 0;
  for (int j = 0; j < c; ++j) {
    require(std::isfinite(x[j]), "finite input");
    if ((long double)x[j] > maximum) maximum = x[j];
  }
  for (int j = 0; j < c; ++j) sum += std::exp((long double)x[j] - maximum);
  for (int j = 0; j < c; ++j) {
    long double ideal = std::exp((long double)x[j] - maximum) / sum;
    long double error = std::fabs((long double)y[j] - ideal);
    if (error > max_abs) max_abs = error;
    require(std::isfinite(y[j]) && y[j] >= 0 && y[j] <= 1, "probability range");
    require(error <= 1e-4L + std::fabs(ideal) * FLT_EPSILON, "ideal source tolerance");
    mass += y[j];
    if (j && x[j] == x[j-1]) require(exact(y[j], y[j-1]), "equal logits equal probabilities");
    if (j && x[j] > x[j-1]) require(y[j] >= y[j-1], "probability monotonicity");
    if (j && x[j] < x[j-1]) require(y[j] <= y[j-1], "probability monotonicity");
  }
  long double e = std::fabs(mass - 1);
  if (e > max_mass) max_mass = e;
  require(e <= 1e-3L, "probability mass");
  ++rows_checked;
}

// Independent glibc random TYPE_3 additive recurrence; seed0 is mapped to1.
// Source uses libc rand, so input equivalence is platform-qualified, not a new RNG.
struct RandomBits {
  std::uint32_t state[344];
  std::uint64_t pos;
  RandomBits() : state{}, pos(344) {
    state[0] = 1;
    for (int i = 1; i < 31; ++i) state[i] = std::uint64_t(state[i-1]) * 16807 % 2147483647;
    for (int i = 31; i < 34; ++i) state[i] = state[i-31];
    for (int i = 34; i < 344; ++i) state[i] = state[i-31] + state[i-3];
  }
  std::uint32_t next() {
    std::uint32_t v = state[(pos - 31) % 344] + state[(pos - 3) % 344];
    state[pos % 344] = v;
    ++pos;
    return v >> 1;
  }
};

static void fixtures() {
  const int sizes[] = {1,2,3,7,31,32,33,63,64,65,127,129,255,257,1023,1025,50257};
  const int blocks[] = {1,2,4,8,16,32,64,128,256,512,1024};
  int cases = 0;
  for (int c : sizes) for (int pattern = 0; pattern < 7; ++pattern) {
    const int n = 3;
    std::vector<float> x(n*c), y(n*c), gold(n*c), ref(n*c), shifted(n*c), sy(n*c);
    for (int row = 0; row < n; ++row) for (int j = 0; j < c; ++j) {
      float v = 0;
      if (pattern == 0) v = float(row) - 3;
      if (pattern == 1) v = float((j*17 + row*3) % 65 - 32) * .0625f;
      if (pattern == 2) v = float(j % 201 - 100) * 10;
      if (pattern == 3) v = j == (row+1)%c ? 80.f : -80.f;
      if (pattern == 4) v = j%2 ? -FLT_MAX : FLT_MAX;
      if (pattern == 5) v = float((c-j)%137 - 68) * .25f;
      if (pattern == 6) v = j == c-1 ? 19.f : float(j%7)*.125f;
      x[row*c+j] = v;
      shifted[row*c+j] = v + 32.f;
    }
    softmax_forward_cpu(ref.data(), x.data(), n, c);
    for (int kind = 1; kind <= 2; ++kind) for (int block : blocks) {
      ++cases;
      std::fill(y.begin(), y.end(), -9.f);
      softmax_forward(kind, y.data(), x.data(), n, c, block);
      source_softmax(kind, gold.data(), x.data(), n, c, block);
      for (int i = 0; i < n*c; ++i) {
        require(exact(y[i], gold[i]), "source CPU bit equivalence");
        require(std::fabs(y[i] - ref[i]) <= 1e-4f + std::fabs(ref[i])*FLT_EPSILON,
                "original CPU reference tolerance");
      }
      for (int row = 0; row < n; ++row) math_row(x.data()+row*c, y.data()+row*c, c);
      if (pattern == 1 || pattern == 5 || pattern == 6) {
        softmax_forward(kind, sy.data(), shifted.data(), n, c, block);
        for (int i = 0; i < n*c; ++i)
          require(exact(y[i], sy[i]), "exact representable constant shift");
      }
      // Repeated calls physically write all outputs and leave input unchanged.
      std::fill(sy.begin(), sy.end(), -9.f);
      softmax_forward(kind, sy.data(), x.data(), n, c, block);
      require(std::memcmp(y.data(), sy.data(), y.size()*sizeof(float)) == 0, "repeat output");
    }
  }
  // Analytic nonuniform three-class example: weights1,2,4 and partition7.
  float x[] = {0.f, std::log(2.f), std::log(4.f)}, y[3];
  softmax_forward(2, y, x, 1, 3, 64);
  for (int j = 0; j < 3; ++j) require(std::fabs((long double)y[j] - (1<<j)/7.L) < 1e-6L,
                                    "analytic weights1:2:4");
  RandomBits rng;
  std::srand(0);
  for (int i = 0; i < 1000000; ++i) require(rng.next() == (unsigned)std::rand(), "independent RNG");
  std::printf("Fixtures cases=%d\n", cases);
}

static FILE* open_state(const char* dir, int kind, int block, int phase, int rows, int cols) {
  char path[4096];
  int len = std::snprintf(path, sizeof(path), "%s/k%d-b%d-p%d.bin", dir, kind, block, phase);
  if (len < 0 || std::size_t(len) >= sizeof(path)) return nullptr;
  FILE* f = std::fopen(path, "rb");
  if (!f) { std::perror(path); return nullptr; }
  std::uint32_t h[7], want[7] = {0x534d5831,1,(unsigned)kind,(unsigned)block,
                                 (unsigned)phase,(unsigned)rows,(unsigned)cols};
  if (std::fread(h, sizeof(h), 1, f) != 1 || std::memcmp(h, want, sizeof(h))) {
    std::fprintf(stderr, "Bad state header %s\n", path); std::fclose(f); return nullptr;
  }
  return f;
}
static void read_row(FILE* f, float* x, int c) {
  if (std::fread(x, sizeof(float), c, f) != std::size_t(c)) {
    std::fprintf(stderr, "Truncated actual-state file\n"); std::exit(2);
  }
}
// Authentic failure rows from the preserved first full baseline run. No
// synthetic replacement: reconstruct the original complete RNG/outlier schedule.
// Optional directory verifies generated rows/reference against actual v1 bytes.
static void authentic_failed_rows(const char* dir) {
  const int n=8192,c=50257;
  const std::size_t indices[10]={102906,270556,376785,683768,910621,
    1458307,1583797,1927480,2064072,2119039};
  const std::uint64_t total=std::uint64_t(n)*c;
  RandomBits outlier_rng;
  for(std::uint64_t i=0;i<total;++i) outlier_rng.next();
  std::vector<int> outliers(n*3);
  for(int& index:outliers) index=outlier_rng.next()%c;
  std::vector<float> x(10*c),ref(10*c),y(10*c),gold(10*c);
  RandomBits rng;
  int selected=0;
  const int last=int(indices[9]/c);
  for(int row=0;row<=last;++row) {
    bool keep=selected<10 && row==int(indices[selected]/c);
    for(int col=0;col<c;++col) {
      float value=(float(rng.next())/RAND_MAX)*2.0-1.0;
      if(keep) x[selected*c+col]=value;
    }
    if(keep) {
      for(int k=0;k<3;++k) x[selected*c+outliers[row*3+k]]*=20;
      ++selected;
    }
  }
  require(selected==10,"all authentic failed rows generated");
  softmax_forward_cpu(ref.data(),x.data(),10,c);
  if(dir) {
    FILE* input=open_state(dir,1,0,0,n,c);
    FILE* reference=open_state(dir,1,0,1,n,c);
    if(!input || !reference) std::exit(2);
    std::vector<float> actual(c);
    for(int row=0;row<10;++row) {
      const long offset=long(7*sizeof(std::uint32_t)+std::uint64_t(indices[row]/c)*c*sizeof(float));
      require(std::fseek(input,offset,SEEK_SET)==0,"seek authentic v1 input row");
      read_row(input,actual.data(),c);
      require(std::memcmp(actual.data(),x.data()+row*c,c*sizeof(float))==0,"authentic failed input row byte identity");
      require(std::fseek(reference,offset,SEEK_SET)==0,"seek authentic v1 reference row");
      read_row(reference,actual.data(),c);
      require(std::memcmp(actual.data(),ref.data()+row*c,c*sizeof(float))==0,"authentic failed reference row byte identity");
    }
    require(std::fclose(input)==0 && std::fclose(reference)==0,"close v1 regression receipts");
  }
  // Keep the actual failure as a permanent counterexample to the old flat fold.
  long double worst_old=0;
  for(int row=0;row<10;++row) {
    const float* values=x.data()+row*c;
    float maximum=-INFINITY,sum=0;
    for(int col=0;col<c;++col) maximum=fmaxf(values[col],maximum);
    for(int col=0;col<c;++col) sum+=expf(values[col]-maximum);
    int col=indices[row]%c;
    float old=expf(values[col]-maximum)/sum,expected=ref[row*c+col];
    long double error=std::fabs((long double)old-expected);
    worst_old=std::max(worst_old,error);
    require(error>1e-4f+std::fabs(expected)*FLT_EPSILON,"authentic v1 flat-fold failure reproduced");
  }
  for(int kind=1;kind<=2;++kind) for(int block: {64,128,256,512,1024}) {
    softmax_forward(kind,y.data(),x.data(),10,c,block);
    source_softmax(kind,gold.data(),x.data(),10,c,block);
    for(int i=0;i<10*c;++i) {
      require(exact(y[i],gold[i]),"authentic regression source worker/tree bits");
      require(std::isfinite(y[i]) && std::fabs(y[i]-ref[i])<=1e-4f+std::fabs(ref[i])*FLT_EPSILON,
              "authentic failed rows original unchanged tolerance");
    }
    for(int row=0;row<10;++row) math_row(x.data()+row*c,y.data()+row*c,c);
  }
  std::printf("Authentic regressions PASS: 10 failed rows/100 row-kind-block cases, old-flat maxerror=%.12Lg%s\n",
    worst_old,dir ? ", v1 actual input/reference bytes matched" : "");
}

static int preflight_baseline(const char* dir) {
  const int n=8192,c=50257;
  FILE* input=open_state(dir,1,0,0,n,c);
  FILE* reference=open_state(dir,1,0,1,n,c);
  if(!input || !reference) return 2;
  RandomBits outlier_rng;
  for(std::uint64_t i=0;i<std::uint64_t(n)*c;++i) outlier_rng.next();
  std::vector<int> outliers(n*3);
  for(int& index:outliers) index=outlier_rng.next()%c;
  RandomBits rng;
  std::vector<float> x(c),expected_x(c),ref(c),actual_ref(c),y(c),gold(c);
  for(int row=0;row<n;++row) {
    read_row(input,x.data(),c); read_row(reference,actual_ref.data(),c);
    for(int col=0;col<c;++col) expected_x[col]=(float(rng.next())/RAND_MAX)*2.0-1.0;
    for(int k=0;k<3;++k) expected_x[outliers[row*3+k]]*=20;
    require(std::memcmp(x.data(),expected_x.data(),c*sizeof(float))==0,"preflight complete authentic RNG/input");
    softmax_forward_cpu(ref.data(),x.data(),1,c);
    require(std::memcmp(ref.data(),actual_ref.data(),c*sizeof(float))==0,"preflight complete v1 original reference");
    for(int block: {64,128,256,512,1024}) {
      softmax_forward(1,y.data(),x.data(),1,c,block);
      source_softmax(1,gold.data(),x.data(),1,c,block);
      for(int col=0;col<c;++col) {
        require(exact(y[col],gold[col]),"preflight baseline worker/tree source bits");
        require(std::isfinite(y[col]) && std::fabs(y[col]-ref[col])<=1e-4f+std::fabs(ref[col])*FLT_EPSILON,
                "preflight all authentic baseline original tolerance");
      }
    }
    if(row%1024==0) std::printf("preflight actual baseline row=%d/%d checks=%llu\n",row,n,
                                 (unsigned long long)checks);
  }
  require(std::fgetc(input)==EOF && !std::ferror(input),"preflight exact input length");
  require(std::fgetc(reference)==EOF && !std::ferror(reference),"preflight exact reference length");
  require(std::fclose(input)==0 && std::fclose(reference)==0,"preflight close");
  std::printf("Preflight PASS: every8192x50257 authentic field/all5baseline blocks source bits and original tolerance\n");
  return 0;
}

static int full_check(const char* dir) {
  const int n = 8192, c = 50257;
  const std::uint64_t count = std::uint64_t(n)*c;
  const int blocks[5] = {64,128,256,512,1024};
  // Advance a separate recurrence through ALL411705344 input draws to recover
  // the source's subsequent24576 outlier indices before checking streamedrows.
  RandomBits before_outliers;
  for (std::uint64_t i = 0; i < count; ++i) before_outliers.next();
  std::vector<int> indices(n*3);
  for (int& v : indices) v = before_outliers.next() % c;
  for (int kind = 1; kind <= 2; ++kind) {
    FILE* files[12] = {};
    files[0] = open_state(dir, kind, 0, 0, n, c);
    files[1] = open_state(dir, kind, 0, 1, n, c);
    for (int b = 0; b < 5; ++b) {
      files[2+b*2] = open_state(dir, kind, blocks[b], 2, n, c);
      files[3+b*2] = open_state(dir, kind, blocks[b], 3, n, c);
    }
    bool ok = true;
    for (FILE* f : files) if (!f) ok = false;
    if (!ok) { for (FILE* f : files) if (f) std::fclose(f); return 2; }
    RandomBits rng;
    std::vector<float> x(c), actual(c), original_ref(c), gold(c), ref(c), expected_x(c);
    for (int row = 0; row < n; ++row) {
      read_row(files[0], x.data(), c);
      for (int j = 0; j < c; ++j)
        expected_x[j] = (float(rng.next()) / RAND_MAX) * 2.0 - 1.0;
      for (int k = 0; k < 3; ++k) expected_x[indices[row*3+k]] *= 20;
      for (int j = 0; j < c; ++j) require(exact(x[j], expected_x[j]), "actual complete source RNG/outliers");
      read_row(files[1], original_ref.data(), c);
      softmax_forward_cpu(ref.data(), x.data(), 1, c);
      for (int j = 0; j < c; ++j) require(exact(ref[j], original_ref[j]), "actual original reference");
      math_row(x.data(), original_ref.data(), c);
      for (int b = 0; b < 5; ++b) {
        // Source replay once per immutable row/block. NOT a claim of a second
        // 505-call timed source run; production executes every original call.
        source_softmax(kind, gold.data(), x.data(), 1, c, blocks[b]);
        for (int phase = 0; phase < 2; ++phase) {
          read_row(files[2+b*2+phase], actual.data(), c);
          for (int j = 0; j < c; ++j) {
            require(exact(actual[j], gold[j]), "actual all source output bits");
            require(std::isfinite(actual[j]) && std::fabs(actual[j]-ref[j]) <=
                      1e-4f + std::fabs(ref[j])*FLT_EPSILON, "actual original tolerance");
          }
          math_row(x.data(), actual.data(), c);
        }
      }
      if (row%256 == 0) std::printf("actual kernel=%d row=%d/%d checks=%llu\n",kind,row,n,
                                    (unsigned long long)checks);
    }
    for (FILE* f : files) {
      require(std::fgetc(f) == EOF && !std::ferror(f), "exact state length/no readerror");
      require(std::fclose(f) == 0, "state close");
    }
  }
  return 0;
}

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  if (argc == 3 && std::strcmp(argv[1], "--check-dir") == 0) {
    if (full_check(argv[2])) return 2;
  } else if (argc == 3 && std::strcmp(argv[1], "--regressions") == 0) {
    authentic_failed_rows(argv[2]);
  } else if (argc == 3 && std::strcmp(argv[1], "--preflight-baseline") == 0) {
    if(preflight_baseline(argv[2])) return 2;
  } else if (argc == 1) { fixtures(); authentic_failed_rows(nullptr); }
  else { std::fprintf(stderr, "Usage: %s [--check-dir DIR|--regressions V1DIR|--preflight-baseline V1DIR]\n", argv[0]); return 2; }
  std::printf("%s checks=%llu rows=%llu failures=%llu maxabs=%.12Lg maxmass=%.12Lg\n",
    failures ? "FAIL" : "PASS", (unsigned long long)checks,
    (unsigned long long)rows_checked, (unsigned long long)failures, max_abs, max_mass);
  return failures ? 1 : 0;
}
