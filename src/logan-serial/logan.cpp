#include "logan.h"
#include <algorithm>
#include <cstdint>
#include <vector>

int extend(const std::string &query, const std::string &database,
           int drop, Seed &seed, bool left) {
  const int undef = -32767;
  int cols = int(query.size())+1, rows = int(database.size())+1;
  // CUDA returns before writing a score for empty segments. Define that
  // uninitialized result as the mathematical zero-length extension score.
  if (rows == 1 || cols == 1) return 0;
  // Include both guard cells (the original device allocation omits these).
  std::vector<int16_t> storage1(cols+2), storage2(cols+2), storage3(cols+2);
  int16_t *a = storage1.data(), *b = storage2.data(), *c = storage3.data();
  int na=0, nb=1, nc=2, oa=0, ob=0, oc=0;
  b[0]=0; c[0]=-1; c[1]=-1;
  int lo=1, hi=2, d=1, best=0, lower=0, upper=0;
  while (lo < hi) {
    ++d;
    int16_t *tmp=a; a=b; b=c; c=tmp;
    int n=na; na=nb; nb=nc; nc=n;
    oa=ob; ob=oc; oc=lo-1;
    nc=hi+1-oc;
    c[0]=undef; c[hi-oc]=undef;
    if (-d > best-drop) {
      if (oc==0) c[0]=int16_t(-d);
      if (d-hi==0) c[hi-oc]=int16_t(-d);
    }
    for (int col=lo; col<hi; ++col) {
      int value=std::max(int(b[col-ob]),int(b[col-ob-1]))-1;
      int score=query[col-1]==database[col+rows-d-1] ? 1 : -1;
      value=std::max(int(a[col-oa-1])+score,value);
      c[col-oc]=int16_t(value < best-drop ? undef : value);
    }
    for (int j=0; j<nc; ++j) best=std::max(best,int(c[j]));
    while (lo-oc<nc && c[lo-oc]==undef &&
           lo-ob-1<nb && b[lo-ob-1]==undef) ++lo;
    while (hi-oc>0 && c[hi-oc-1]==undef && b[hi-ob-1]==undef) --hi;
    ++hi;
    lower=std::min(lower,2*lo-d);
    upper=std::max(upper,2*(hi-1)-2-d);
    lo=std::max(lo,d+2-rows);
    hi=std::min(hi,cols);
  }
  int col=nc+oc-2, row=d-col, score=c[col-oc];
  if (score==undef) {
    if (nb>=2 && b[nb-2]!=undef) {
      col=nb+ob-2; row=d-1-col; score=b[col-ob];
    } else if (nb>2 && b[nb-3]!=undef) {
      col=nb+ob-3; row=d-1-col; score=b[col-ob];
    }
  }
  if (score==undef) {
    for (int j=0; j<na; ++j) if (a[j]>score) {
      score=a[j]; col=j+oa; row=d-2-col;
    }
  }
  if (score!=undef) {
    if (left) {
      seed.lower=std::min(seed.lower,seed.beginDiag+lower);
      seed.upper=std::max(seed.upper,seed.beginDiag+upper);
      seed.beginH-=row; seed.beginV-=col;
    } else {
      seed.upper=std::max(seed.upper,seed.endDiag-lower);
      seed.lower=std::min(seed.lower,seed.endDiag-upper);
      seed.endH+=row; seed.endV+=col;
    }
  }
  return score;
}
