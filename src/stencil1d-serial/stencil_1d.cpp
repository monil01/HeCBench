/*
   Serial reference for the 1D stencil benchmark.
*/

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cerrno>
#include <climits>
#include "kernel.h"
#include "state_io.h"

#define RADIUS 7
#define BLOCK_SIZE 256

static int positive(const char*s){
  if(!*s)return 0;
  for(const char*p=s;*p;++p)if(*p<'0'||*p>'9')return 0;
  errno=0;char*end;long value=std::strtol(s,&end,10);
  return errno||*end||value<=0||value>INT_MAX?0:static_cast<int>(value);
}
int main(int argc, char *argv[]) {
  if (argc != 3) {
    std::printf("Usage: %s <length> <repeat>\n", argv[0]);
    std::printf("length is a multiple of %d\n", BLOCK_SIZE);
    return 1;
  }

  const int length = positive(argv[1]);
  const int repeat = positive(argv[2]);
  const int size = length;

  if (length <= 0 || repeat <= 0 || (length % BLOCK_SIZE) != 0 || length > INT_MAX/15) {
    std::printf("length must be a positive multiple of %d and repeat > 0\n",
                BLOCK_SIZE);
    return 1;
  }

  const int pad_size=length+RADIUS;
  int *a = (int *)std::malloc((size_t)pad_size * sizeof(int));
  int *b = (int *)std::malloc((size_t)size * sizeof(int));
  if (a == NULL || b == NULL) {
    std::printf("allocation failed\n");
    std::free(a);
    std::free(b);
    return 1;
  }

  for (int i = 0; i < pad_size; ++i) {
    a[i] = i;
  }

  auto start = std::chrono::steady_clock::now();
  for (int r = 0; r < repeat; ++r) {
    stencil_1d(a,b,length);
  }
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average kernel execution time: %f (s)\n",
              (time * 1e-9f) / repeat);

  bool ok = true;
  for (int i = 0; i < 2 * RADIUS; ++i) {
    int s = 0;
    for (int j = i; j <= i + 2 * RADIUS; ++j) {
      s += (j < RADIUS) ? 0 : (a[j] - RADIUS);
    }
    if (s != b[i]) {
      std::printf("Error at %d: %d (host) != %d (device)\n", i, s, b[i]);
      ok = false;
      break;
    }
  }

  for (int i = 2 * RADIUS; i < length; ++i) {
    int s = 0;
    for (int j = i - RADIUS; j <= i + RADIUS; ++j) {
      s += a[j];
    }
    if (s != b[i]) {
      std::printf("Error at %d: %d (host) != %d (device)\n", i, s, b[i]);
      ok = false;
      break;
    }
  }

  std::printf("%s\n", ok ? "PASS" : "FAIL");
  const bool captured=stencil_state(a,b,length,repeat);
  std::free(a);
  std::free(b);
  return ok && captured ? 0 : 1;
}
