#pragma once
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <limits>

// Independent glibc TYPE_3 additive generator, no call to libc rand/random.
struct OracleRng {
  uint32_t state[31]; int f=3,r=0;
  explicit OracleRng(unsigned seed) {
    state[0]=seed?seed:1;
    for(int i=1;i<31;++i) state[i]=static_cast<uint32_t>((16807LL*state[i-1])%2147483647);
    for(int i=0;i<310;++i) next();
  }
  unsigned next() {
    uint32_t sum=state[f]+state[r]; state[f]=sum;
    if(++f==31) f=0;
    if(++r==31) r=0;
    return (sum>>1)&0x7FFFFFFFu;
  }
};
inline void oracleRequire(bool ok,const char *why) {
  if(!ok) { std::fprintf(stderr,"Independent FAIL: %s\n",why); std::exit(1); }
}
// Test-only row-major longest-path evaluator, not the production tile/wavefront.
inline std::vector<int64_t> oracleDP(const std::vector<int> &scores,int n,int penalty) {
  int s=n+1; std::vector<int64_t> d(static_cast<size_t>(s)*s);
  for(int k=1;k<=n;++k) d[k]=d[static_cast<size_t>(k)*s]=-static_cast<int64_t>(k)*penalty;
  for(int i=1;i<=n;++i) for(int j=1;j<=n;++j) {
    size_t k=static_cast<size_t>(i)*s+j;
    d[k]=std::max({d[k-s-1]+scores[k],d[k-1]-penalty,d[k-s]-penalty});
  }
  return d;
}
// Independent exhaustive enumeration of ALL monotone edit paths, no DP cache.
inline int64_t allPaths(const std::vector<int> &scores,int stride,int i,int j,int penalty) {
  if(!i) return -static_cast<int64_t>(j)*penalty;
  if(!j) return -static_cast<int64_t>(i)*penalty;
  int64_t diagonal=allPaths(scores,stride,i-1,j-1,penalty)+scores[static_cast<size_t>(i)*stride+j];
  int64_t gapA=allPaths(scores,stride,i-1,j,penalty)-penalty;
  int64_t gapB=allPaths(scores,stride,i,j-1,penalty)-penalty;
  return std::max({diagonal,gapA,gapB});
}
