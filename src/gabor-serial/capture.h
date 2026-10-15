#pragma once
#include <cstdio>
#include <cstddef>
#include <cstdint>
#include <string>
class Capture {
  FILE* file_=nullptr;
  bool compare_=false;
  std::string path_;
  size_t count_;
  void bytes(const double* field);
public:
  Capture(int height,int width,int repeat);
  ~Capture();
  bool enabled() const {return !path_.empty();}
  void reference(const double* field);
  void first(const double* field);
  void final(const double* field);
};
