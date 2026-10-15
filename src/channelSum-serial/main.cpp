#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cerrno>
#include "kernels.h"
#include "capture.h"

using scalar_t = int;

int main(int argc, char *argv[]) {
  if (argc != 4) {
    std::printf("Usage: %s <width> <height> <repeat>\n", argv[0]);
    return 1;
  }
  int values[3];
  for(int a=0;a<3;++a) {
    char* end=nullptr;errno=0;long v=std::strtol(argv[a+1],&end,10);
    if(errno || !*argv[a+1] || *end || v<1 || v>INT_MAX)return 1;
    values[a]=int(v);
  }
  const int w=values[0],h=values[1],repeat=values[2];
  if(int64_t(w)*h > INT_MAX/(64*512))return 1;
  bool all_ok = true;

  for (int n = 1; n <= 64; n *= 4) {
    for (int c = 32; c <= 512; c *= 4) {
      std::printf("\n(N=%d C=%d W=%d H=%d)\n", n, c, w, h);
      std::fflush(stdout);
      int numel = n * c * w * h;
      scalar_t *x = (scalar_t *)std::malloc((size_t)numel * sizeof(scalar_t));
      scalar_t *sum = (scalar_t *)std::malloc((size_t)c * sizeof(scalar_t));
      scalar_t *sumsq = (scalar_t *)std::malloc((size_t)c * sizeof(scalar_t));
      scalar_t *ref = (scalar_t *)std::malloc((size_t)c * sizeof(scalar_t));
      if (!x || !sum || !sumsq || !ref) {
        std::free(x);std::free(sum);std::free(sumsq);std::free(ref);
        std::fprintf(stderr,"allocation failed\n");return 2;
      }
      std::srand(numel);
      for (int i = 0; i < numel; i++) x[i] = std::rand() % 256;
      const char* capture=std::getenv("CHANNEL_SUM_CAPTURE_DIR");
      bool io_ok=!capture || capture_input(capture,n,c,w,h,repeat,x,numel);

      auto start = std::chrono::steady_clock::now();
      for (int i = 0; i < repeat; i++) channel_sum_nhwc(n, c, w * h, x, sum, sumsq);
      auto end = std::chrono::steady_clock::now();
      long time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
      // Save actual BOTH fields before the original reference overwrites sq.
      if(capture && !capture_output(capture,n,c,w,h,repeat,"nhwc",sum,sumsq))io_ok=false;
      ref_nhwc(n, c, w * h, x, ref, sumsq);
      bool ok = check(c, sum, ref);
      all_ok = all_ok && ok;
      std::printf("Average time of channel sum (nhwc): %f (ms)\n", (time * 1e-6f) / repeat);
      std::printf("Verification %s for channel sum (nhwc)\n", ok ? "PASS" : "FAIL");
      std::fflush(stdout);

      start = std::chrono::steady_clock::now();
      for (int i = 0; i < repeat; i++) channel_sum_nchw(n, c, w * h, x, sum, sumsq);
      end = std::chrono::steady_clock::now();
      time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
      if(capture && !capture_output(capture,n,c,w,h,repeat,"nchw",sum,sumsq))io_ok=false;
      ref_nchw(n, c, w * h, x, ref, sumsq);
      ok = check(c, sum, ref);
      all_ok = all_ok && ok;
      std::printf("Average time of channel sum (nchw): %f (ms)\n", (time * 1e-6f) / repeat);
      std::printf("Verification %s for channel sum (nchw)\n", ok ? "PASS" : "FAIL");
      std::fflush(stdout);
      std::free(x);
      std::free(sum);
      std::free(sumsq);
      std::free(ref);
      if(!io_ok){std::fprintf(stderr,"capture failure\n");return 1;}
    }
  }
  return all_ok ? 0 : 1;
}
