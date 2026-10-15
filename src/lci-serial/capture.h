#pragma once
#include <cstdio>
#include <cstddef>
class Capture {
  FILE* file_ = nullptr;
  bool compare_ = false;
  void bytes(const void* data, size_t size);
public:
  Capture();
  ~Capture();
  void record(int seed, double t, const double* c, const double* n);
  void finish(int seed, const double* c);
};
