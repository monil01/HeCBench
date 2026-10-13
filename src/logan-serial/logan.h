#ifndef LOGAN_SERIAL_H
#define LOGAN_SERIAL_H
#include <string>
struct Seed {
  int beginH, beginV, endH, endV, lower, upper, beginDiag, endDiag;
  Seed(int h, int v, int k) : beginH(h), beginV(v), endH(h+k), endV(v+k),
    lower(h-v), upper(h-v), beginDiag(h-v), endDiag(h-v) {}
};
// Database is stored backwards, as in the original packed CUDA segments.
int extend(const std::string &query, const std::string &database,
           int drop, Seed &seed, bool left);
#endif
