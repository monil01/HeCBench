#pragma once
#include <cstdio>
#include <cstddef>
#include <cstdint>
class Capture {
  FILE* file_=nullptr;
  bool compare_=false;
  void bytes(const void* data,size_t n);
public:
  Capture(int outer,int inner,int repeat);
  ~Capture();
  void inputs(const float* logits,const float* targets,size_t count);
  void output(int logD,int unjoined,const float* out,size_t count);
  void finish();
};
