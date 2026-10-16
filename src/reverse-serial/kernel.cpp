#include "kernel.h"

// Preserve all count physical copies and source shared-memory barriers.
// A separate non-LTO translation unit keeps each invocation observable.
void reverse_many(int* values,int count) {
  const int len=256;
  for(int j=0;j<count;++j) {
    int s[len];
    for(int t=0;t<len;++t)s[t]=values[t];
    for(int t=0;t<len;++t)values[t]=s[len-t-1];
  }
}
