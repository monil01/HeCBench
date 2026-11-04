#ifndef DWCONV1D_SOURCE_FP32_H
#define DWCONV1D_SOURCE_FP32_H
#include <cmath>
#include <algorithm>
#include <vector>

// Separate host transcription of timex.cu's four scalar lanes and tails,
// with input-gradient reduction aligned to run.py's designated FP32
// RUN_PYTORCH/autograd acceptance reference. The inherited CUDA lane
// rotation/FMA order is retained in the immutable before-source snapshot.
// fma(float,float,float) retains forward/weight-gradient contraction.
// No calls to production forward/backward or double mathematical oracle.
static void source_fp32(const std::vector<float>& w, const std::vector<float>& k,
                        int B, int C, int T, float eps,
                        std::vector<float>& y, std::vector<float>& dw,
                        std::vector<float>& dk, float& loss) {
  y.resize(k.size());
  dk.resize(k.size());
  std::vector<float> g(k.size()), gw(k.size());
  for (int b=0; b<B; ++b) for (int c=0; c<C; ++c) {
    const size_t base=(size_t(b)*C+c)*T;
    for (int t=0; t<T; t+=4) {
      const int lanes=std::min(4,T-t);
      float ss[4]={eps,eps,eps,eps};
      for (int u=0; u<=t; ++u)
        for (int lane=0; lane<lanes; ++lane)
          ss[lane]=std::fma(w[c*T+T-t+u-1-lane],k[base+u],ss[lane]);
      for (int lane=0; lane<lanes; ++lane) {
        for (int r=1; r<=lane; ++r)
          ss[lane]=std::fma(w[c*T+T-1-lane+r],k[base+t+r],ss[lane]);
        y[base+t+lane]=ss[lane];
      }
    }
  }
  float bins[64]={};
  bool occupied[64]={};
  for (size_t i=0; i<y.size(); ++i) {
    const float h=std::tanh(y[i]);
    const float square=y[i]*y[i];
    const float term=square-h;
    float part=term;
    int level=0;
    while (occupied[level]) {
      part=bins[level]+part;
      occupied[level]=false;
      ++level;
    }
    bins[level]=part;
    occupied[level]=true;
    const float tanh_backward=-(1.f-h*h);
    const float square_backward=y[i]+y[i];
    g[i]=square_backward+tanh_backward;
  }
  loss=0.f;
  // Assemble remaining right-hand blocks from small to large.
  for (int level=0; level<64; ++level)
    if (occupied[level]) loss=bins[level]+loss;
  for (int b=0; b<B; ++b) for (int c=0; c<C; ++c) {
    const size_t base=(size_t(b)*C+c)*T;
    for (int t=0; t<T; t+=4) {
      const int lanes=std::min(4,T-t);
      float sw[4]={0,0,0,0}, sk[4]={0,0,0,0};
      for (int u=0; u<=t; ++u)
        for (int lane=0; lane<lanes; ++lane)
          sw[lane]=std::fma(g[base+T-t+u-1-lane],k[base+u],sw[lane]);
      for (int lane=0; lane<lanes; ++lane) {
        for (int r=1; r<=lane; ++r)
          sw[lane]=std::fma(g[base+T-1-lane+r],k[base+t+r],sw[lane]);
        gw[base+t+lane]=sw[lane];
      }
      for (int lane=0; lane<lanes; ++lane) {
        for (int q=t+lane; q<T; ++q)
          sk[lane] += g[base+T-1+t+lane-q]*w[c*T+q];
        dk[base+t+lane]=sk[lane];
      }
    }
  }
  dw.assign(w.size(),0.f);
  for (int b=0; b<B; ++b)
    for (size_t q=0; q<w.size(); ++q) dw[q]+=gw[b*w.size()+q];
}
#endif
