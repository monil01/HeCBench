#pragma once
#include <cstdio>
#include <cstddef>
// Optional full-array evidence outside the timed region; never used by the solver.
class Capture {
  FILE* file_ = nullptr;
  bool compare_ = false;
  size_t count_;
public:
  Capture(int nx, int ny, int nz, int repeat, size_t count);
  ~Capture();
  void field(const float* values);
  void finish();
};
