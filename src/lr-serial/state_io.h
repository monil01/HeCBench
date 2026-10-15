#ifndef LR_STATE_IO_H
#define LR_STATE_IO_H
#include <stdio.h>
#include <stdlib.h>
#include <limits.h>
#include "linear.h"

// Source float->int was undefined for degenerate data: fail, don't invent R2.
static inline int checked_r2(float value)
{
  if (!isfinite(value) || (double)value < INT_MIN || (double)value > INT_MAX) {
    fprintf(stderr, "Undefined/nonfinite R-squared result\n"); exit(1);
  }
  return (int)value;
}

// Optional raw evidence OUTSIDE original kernel timers. Stage format:
// count*width FP32 group values followed by width FP32 totals.
static inline void dump_stage(const char *stage, const void *groups,
                              size_t count, size_t width, const void *total)
{
  const char *prefix = getenv("LR_STATE_DUMP");
  if (!prefix) return;
  char path[4096];
  int len = snprintf(path, sizeof(path), "%s.%s", prefix, stage);
  if (len < 0 || (size_t)len >= sizeof(path)) {
    fprintf(stderr, "State path too long\n"); exit(1);
  }
  FILE *file = fopen(path, "wb");
  if (!file) { perror("State dump"); exit(1); }
  if ((count && fwrite(groups, width * sizeof(float), count, file) != count) ||
      fwrite(total, sizeof(float), width, file) != width || fclose(file)) {
    fprintf(stderr, "State dump write failed\n"); exit(1);
  }
}
#endif
