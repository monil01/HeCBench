#include "utils.h"
#include <vector>
#include <cstring>
#include <cmath>
#include <algorithm>

static int observed_rand();
static bool observed_compare(float *, float *);
// Run the actual production driver/all101 split kernels. Hooks affect ONLY
// test input generation and verification, never production arithmetic.
#define rand observed_rand
#define compareResults observed_compare
#define main benchmark_main
#include "main.cpp"
#undef main
#undef compareResults
#undef rand

static const float weights[3][3]={{0.2f,-0.3f,0.4f},{0.5f,0.6f,0.7f},{-0.8f,-0.9f,0.1f}};
static const long double G[4][3]={{1,0,0},{.5L,.5L,.5L},{.5L,-.5L,.5L},{0,0,1}};
static const long double Bt[4][4]={{1,0,-1,0},{0,1,1,0},{0,-1,1,0},{0,1,0,-1}};
static const long double At[2][4]={{1,1,1,0},{0,1,-1,-1}};
static std::vector<float> input, expected;
static int pattern, input_index, callbacks;
static bool good;
static unsigned long long checked, matrix_checked;
static double maximum_absolute_error;

static int observed_rand() {
  int i=input_index++,r=0;
  if (pattern==0) r=std::rand();
  if (pattern==1) r=((i*37LL+13)%2047-1023)*(RAND_MAX/2048);
  if (pattern==2 && i==0) r=RAND_MAX;
  if (pattern==3 && i==MAP_SIZE*MAP_SIZE-1) r=-RAND_MAX;
  if (pattern==4) r=RAND_MAX/2;
  if (pattern==6) r=((i/MAP_SIZE+i%MAP_SIZE)&1)?-RAND_MAX:RAND_MAX;
  if (pattern==7 && (i/MAP_SIZE==MAP_SIZE-1 || i%MAP_SIZE==MAP_SIZE-1)) r=(i&1)?RAND_MAX:-RAND_MAX;
  input[i]=(float)r/(float)RAND_MAX;
  return r;
}

static void independent_filter(long double u[4][4]) {
  // Explicit bilinear matrix definition, not source specialized expressions.
  for (int i=0;i<4;++i) for (int j=0;j<4;++j) {
    u[i][j]=0;
    for (int r=0;r<3;++r) for (int c=0;c<3;++c)
      u[i][j]+=G[i][r]*(long double)weights[r][c]*G[j][c];
  }
}
static void independent_expected() {
  const int n=MAP_SIZE-2;
  // True direct cross-correlation, reversed coefficient traversal and widened
  // multiplication/accumulation ONLY in oracle. No production kernel calls.
  for (int x=0;x<n;++x) for (int y=0;y<n;++y) {
    long double sum=0;
    for (int r=2;r>=0;--r) for (int c=2;c>=0;--c)
      sum+=(long double)input[(x+r)*MAP_SIZE+y+c]*weights[r][c];
    expected[x*n+y]=(float)sum;
  }
  // All tiles for original random input and every supplementary small map.
  if (pattern!=0 && MAP_SIZE>65) return;
  long double u[4][4]; independent_filter(u);
  for (int tx=0;tx<(n+1)/2;++tx) for (int ty=0;ty<(n+1)/2;++ty) {
    long double v[4][4]={},m[4][4];
    for (int i=0;i<4;++i) for (int j=0;j<4;++j)
      for (int r=0;r<4;++r) for (int c=0;c<4;++c) {
        int x=2*tx+r,y=2*ty+c;
        if (x<MAP_SIZE && y<MAP_SIZE)
          v[i][j]+=Bt[i][r]*(long double)input[x*MAP_SIZE+y]*Bt[j][c];
      }
    for (int i=0;i<4;++i) for (int j=0;j<4;++j) m[i][j]=v[i][j]*u[i][j];
    for (int i=0;i<2;++i) for (int j=0;j<2;++j) {
      int x=2*tx+i,y=2*ty+j;
      if (x>=n || y>=n) continue;
      long double sum=0;
      for (int r=0;r<4;++r) for (int c=0;c<4;++c) sum+=At[i][r]*m[r][c]*At[j][c];
      // Direct and matrix oracles must round to the same float (no source gate).
      if ((float)sum!=expected[x*n+y]) good=false;
      ++matrix_checked;
    }
  }
}
static bool observed_compare(float *source_expected,float *actual) {
  if (callbacks==0) independent_expected();
  const int count=(MAP_SIZE-2)*(MAP_SIZE-2);
  for (int i=0;i<count;++i) {
    if (!std::isfinite(actual[i]) || !std::isfinite(source_expected[i]) ||
        std::memcmp(actual+i,source_expected+i,sizeof(float))!=0 ||
        percentDiff(expected[i],actual[i])>PERCENT_DIFF_ERROR_THRESHOLD ||
        percentDiff(expected[i],source_expected[i])>PERCENT_DIFF_ERROR_THRESHOLD) {
      if (good) printf("FAIL pattern=%d split=%d output=%d actual=%g independent=%g source=%g\n",pattern,callbacks,i,actual[i],expected[i],source_expected[i]);
      good=false;
    }
    maximum_absolute_error=std::max(maximum_absolute_error,std::fabs((double)actual[i]-expected[i]));
    ++checked;
  }
  // Preserve and exercise actual original source predicate, then POISON every
  // output before the next split. Stale/reused results cannot pass next check.
  bool native=compareResults(source_expected,actual);
  std::fill(actual,actual+count,NAN);
  ++callbacks;
  return native && good;
}
static bool helper_failures() {
  long double oracle[4][4];independent_filter(oracle);
  float transformed[16];WinogradConv2D_2x2_filter_transformation(transformed);
  for (int i=0;i<16;++i)
    if (!std::isfinite(transformed[i]) || percentDiff((float)oracle[i/4][i%4],transformed[i])>PERCENT_DIFF_ERROR_THRESHOLD) return false;
  const int count=(MAP_SIZE-2)*(MAP_SIZE-2);
  std::vector<float> a(count,1.f),b=a;
  if (!compareResults(a.data(),b.data())) return false;
  b.back()=2.f;
  if (compareResults(a.data(),b.data())) return false;
  if (percentDiff(0.009,-0.009)!=0 || percentDiff(1,1)!=0 || percentDiff(1,2)<99) return false;
  // Original compareResults accepts NaN because (> threshold) is false:
  // preserve native API, but our independent verifier explicitly rejects NaN.
  b.back()=NAN;
  if (!compareResults(a.data(),b.data())) return false;
  printf("PASS independent G*g*Gt filter, native corruption/tolerance/small-value rules; source NaN limitation documented\n");
  return true;
}
int main() {
  static_assert(MAP_SIZE>=3,"valid 3x3 convolution input");
  if (!helper_failures()) return 1;
  input.resize(MAP_SIZE*MAP_SIZE);expected.resize((MAP_SIZE-2)*(MAP_SIZE-2));
  for (pattern=0;pattern<8;++pattern) {
    input_index=callbacks=0;good=true;
    std::srand(1); // Explicit replay of the native process's implicit initial seed.
    if (benchmark_main(0,nullptr)!=0 || !good || callbacks!=101 || input_index!=MAP_SIZE*MAP_SIZE) return 1;
    printf("PASS map=%d pattern=%d all101 splits; every output/source CPU exact; independent direct convolution; poison-after-each-split\n",MAP_SIZE,pattern);
  }
  printf("PASS independent Winograd: map=%d split_output_checks=%llu matrix_output_checks=%llu max_abs_error=%g original_threshold_percent=%g\n",MAP_SIZE,checked,matrix_checked,maximum_absolute_error,(double)PERCENT_DIFF_ERROR_THRESHOLD);
  return 0;
}
