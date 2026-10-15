#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cerrno>
#include <climits>
#include <stdexcept>
#include "rotate.hpp"

static int positive(const char* s){errno=0;char* end=nullptr;long n=strtol(s,&end,10);if(errno||end==s||*end||n<=0||n>INT_MAX)throw std::runtime_error("arguments must be positive source-range integers");return int(n);}
struct Buffers{float* a;float* b;~Buffers(){free(a);free(b);}};
static int run(int argc, char** argv) {
  if (argc != 3) {
    printf("Usage: %s <matrix size> <repeat>\n", argv[0]);
    return 1;
  }

  const int n = positive(argv[1]);
  const int repeat = positive(argv[2]);
  if(n>46340)throw std::runtime_error("source signed matrix index overflow");
  const size_t total = (size_t)n * (size_t)n;

  float* serial_res = (float*)malloc(total * sizeof(float));
  float* timed_res = (float*)malloc(total * sizeof(float));
  Buffers memory{serial_res,timed_res};
  if (!serial_res || !timed_res) {
    printf("Allocation failed\n");
    return 1;
  }

  for (int i = 0; i < n; i++) {
    for (int j = 0; j < n; j++) {
      serial_res[i * n + j] = timed_res[i * n + j] = (float)(i * n + j);
    }
  }

  observe_begin(serial_res,timed_res,n,repeat);
  source_calls=0;work=Work{};
  for (int i = 0; i < repeat; i++) {
    source_rotate(serial_res, n);
    observe_call(serial_res,0,i);
  }

  observer_ns=0;
  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) {
    rotate_kernel(timed_res, n);
    observe_call(timed_res,1,i);
  }
  const auto end = std::chrono::steady_clock::now();
  const auto time =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
          .count()-observer_ns;
  printf("Average kernel execution time: %f (s)\n",
         (time * 1e-9f) / repeat);

  bool ok = true;
  for (int i = 0; i < n && ok; i++) {
    for (int j = 0; j < n; j++) {
      if (serial_res[i * n + j] != timed_res[i * n + j]) {
        ok = false;
        break;
      }
    }
  }

  printf("%s\n", ok ? "PASS" : "FAIL");
  observe_end(!ok);

  return ok?0:1;
}
int main(int argc,char** argv){try{return run(argc,argv);}catch(const std::exception& e){fprintf(stderr,"Matrix rotate error: %s\n",e.what());return 2;}}
