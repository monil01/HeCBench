#ifndef NORM2_CAPTURE_H
#define NORM2_CAPTURE_H
#include <cstdio>
#include <cstddef>
struct Capture { FILE *file; bool compare; };
bool capture_open(Capture &c, unsigned repeat, unsigned first, unsigned last);
bool capture_bytes(Capture &c, const void *p, size_t n);
bool capture_input(Capture &c, const float *a, int n);
bool capture_close(Capture &c);
#endif
