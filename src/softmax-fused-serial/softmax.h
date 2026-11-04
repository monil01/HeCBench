#ifndef SOFTMAX_FUSED_HOST_H
#define SOFTMAX_FUSED_HOST_H
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <vector>
#include "dtype.h"

struct Shape { int batches, heads, query, key; };
static size_t rows(const Shape& s) { return size_t(s.batches)*s.heads*s.query; }
static size_t mask_row(size_t row, const Shape& s, int pad) {
  const size_t query=row%size_t(s.query);
  const size_t batch=row/(size_t(s.heads)*s.query);
  return (pad==1 ? query : batch*s.query+query)*s.key;
}
struct Data {
  std::vector<uint16_t> input;
  std::vector<uint8_t> mask;
};
static Data initialize(const Shape& s, Dtype dtype) {
  Data data;
  const size_t r=rows(s), n=r*s.key;
  data.mask.resize(n);
  data.input.resize(n);
  std::srand(123);
  // ALL mask rows consume draws, including unused rows in both layouts.
  for (size_t i=0; i<r; ++i) {
    const int len=std::rand()%(s.key/2);
    for (int k=0; k<s.key; ++k) data.mask[i*s.key+k]=uint8_t(k<len);
  }
  for (size_t i=0; i<n; ++i) {
    // Source make_random has these double literals before the dtype cast;
    // retaining its initializer expression is not a precision workaround.
    const double value=(std::rand()/float(RAND_MAX))*2.0-1.0;
    data.input[i]=encode_initial(value,dtype);
  }
  std::vector<int> outliers(r);
  for (size_t i=0; i<r; ++i) outliers[i]=std::rand()%s.key;
  const float twenty=decode(encode(20.f,dtype),dtype);
  for (int k=0; k<s.query; ++k)
    for (int j=0; j<s.batches*s.heads; ++j) {
      const size_t row=size_t(j)*s.query+k;
      const size_t index=row*s.key+outliers[row];
      data.input[index]=encode(decode(data.input[index],dtype)*twenty,dtype);
    }
  return data;
}

// Existing source CPU reference, with genuine input/output dtype casts.
static void reference(std::vector<uint16_t>& out, const Data& data,
                      float scale, const Shape& s, int pad, Dtype dtype) {
  std::vector<float> tmp(s.key);
  for (size_t r=0; r<rows(s); ++r) {
    const size_t mr=mask_row(r,s,pad);
    float maximum=-10000.f;
    for (int k=0; k<s.key; ++k) {
      tmp[k]=data.mask[mr+k]==1 ? -10000.f : decode(data.input[r*s.key+k],dtype)*scale;
      if (tmp[k]>maximum) maximum=tmp[k];
    }
    const bool fully_masked=maximum==-10000.f;
    float sum=0.f;
    for (int k=0; k<s.key; ++k) { tmp[k]=std::exp(tmp[k]-maximum); sum+=tmp[k]; }
    for (int k=0; k<s.key; ++k)
      out[r*s.key+k]=encode(fully_masked ? 0.f : tmp[k]/sum,dtype);
  }
}

// Plain scalar host simulation of FP32 warp lanes, LDG mapping, and XOR
// shuffle snapshots. Scratch arrays contain only the current row, not caches.
static float lane_sum(const float* values, int count) {
  float sum=0.f;
  for (int i=0; i<count; ++i) sum+=values[i];
  return sum;
}
static void xor_sum(float* sum, int width) {
  float before[32];
  for (int offset=width/2; offset>0; offset/=2) {
    for (int lane=0; lane<width; ++lane) before[lane]=sum[lane];
    for (int lane=0; lane<width; ++lane) sum[lane]=before[lane]+before[lane^offset];
  }
}
static void fused_host(std::vector<uint16_t>& out, const Data& data,
                       float scale, const Shape& s, int pad, Dtype dtype) {
  int power=1;
  while (power<s.key) power*=2;
  const int width=std::min(power,32), iterations=power/width;
  const int ldg=iterations<4 ? 1 : 4;
  for (size_t r=0; r<rows(s); ++r) {
    float values[32][32], maximum[32], sum[32], before[32];
    const size_t mr=mask_row(r,s,pad);
    for (int lane=0; lane<width; ++lane) {
      for (int it=0; it<iterations; it+=ldg)
        for (int e=0; e<ldg; ++e) {
          const int k=ldg*lane+it*width+e;
          values[lane][it+e]=k>=s.key ? -std::numeric_limits<float>::infinity() :
              (data.mask[mr+k]==1 ? -10000.f : decode(data.input[r*s.key+k],dtype)*scale);
        }
      maximum[lane]=values[lane][0];
      for (int it=1; it<iterations; ++it)
        maximum[lane]=maximum[lane]>values[lane][it] ? maximum[lane] : values[lane][it];
    }
    for (int offset=width/2; offset>0; offset/=2) {
      for (int lane=0; lane<width; ++lane) before[lane]=maximum[lane];
      for (int lane=0; lane<width; ++lane)
        maximum[lane]=before[lane]<before[lane^offset] ? before[lane^offset] : before[lane];
    }
    for (int lane=0; lane<width; ++lane) {
      for (int it=0; it<iterations; ++it) {
        values[lane][it]=std::exp(values[lane][it]-maximum[lane]);
      }
      sum[lane]=lane_sum(values[lane],iterations);
    }
    xor_sum(sum,width);
    for (int lane=0; lane<width; ++lane)
      for (int it=0; it<iterations; it+=ldg)
        for (int e=0; e<ldg; ++e) {
          const int k=ldg*lane+it*width+e;
          if (k<s.key) out[r*s.key+k]=encode(maximum[lane]==-10000.f ? 0.f : values[lane][it+e]/sum[lane],dtype);
        }
  }
}
#endif
