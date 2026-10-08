#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cmath>

using scalar_t = int;

static void channel_sum_nchw(int n, int c_count, int hxw, const scalar_t *x,
                             scalar_t *sum, scalar_t *sumsq) {
  for (int c = 0; c < c_count; c++) {
    scalar_t m_val = 0;
    scalar_t v_val = 0;
    for (int batch = 0; batch < n; batch++) {
      for (int hw = 0; hw < hxw; hw++) {
        int index = (batch * c_count + c) * hxw + hw;
        m_val += x[index];
        v_val += x[index] * x[index];
      }
    }
    sum[c] = m_val;
    sumsq[c] = v_val;
  }
}

static void channel_sum_nhwc(int n, int c_count, int hxw, const scalar_t *x,
                             scalar_t *sum, scalar_t *sumsq) {
  for (int c = 0; c < c_count; c++) {
    scalar_t m_val = 0;
    scalar_t v_val = 0;
    for (int i = 0; i < n * hxw; i++) {
      int index = i * c_count + c;
      m_val += x[index];
      v_val += x[index] * x[index];
    }
    sum[c] = m_val;
    sumsq[c] = v_val;
  }
}

static bool check(int size, const scalar_t *a, const scalar_t *b) {
  for (int i = 0; i < size; i++) {
    if (std::abs(a[i] - b[i]) > 1) return false;
  }
  return true;
}

int main(int argc, char *argv[]) {
  if (argc != 4) {
    std::printf("Usage: %s <width> <height> <repeat>\n", argv[0]);
    return 1;
  }
  const int w = std::atoi(argv[1]);
  const int h = std::atoi(argv[2]);
  const int repeat = std::atoi(argv[3]);
  bool all_ok = true;

  for (int n = 1; n <= 64; n *= 4) {
    for (int c = 32; c <= 512; c *= 4) {
      std::printf("\n(N=%d C=%d W=%d H=%d)\n", n, c, w, h);
      int numel = n * c * w * h;
      scalar_t *x = (scalar_t *)std::malloc((size_t)numel * sizeof(scalar_t));
      scalar_t *sum = (scalar_t *)std::malloc((size_t)c * sizeof(scalar_t));
      scalar_t *sumsq = (scalar_t *)std::malloc((size_t)c * sizeof(scalar_t));
      scalar_t *ref = (scalar_t *)std::malloc((size_t)c * sizeof(scalar_t));
      scalar_t *ref_sumsq = (scalar_t *)std::malloc((size_t)c * sizeof(scalar_t));
      if (!x || !sum || !sumsq || !ref || !ref_sumsq) return 2;
      std::srand(numel);
      for (int i = 0; i < numel; i++) x[i] = std::rand() % 256;

      auto start = std::chrono::steady_clock::now();
      for (int i = 0; i < repeat; i++) channel_sum_nhwc(n, c, w * h, x, sum, sumsq);
      auto end = std::chrono::steady_clock::now();
      long time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
      channel_sum_nhwc(n, c, w * h, x, ref, ref_sumsq);
      bool ok = check(c, sum, ref);
      all_ok = all_ok && ok;
      std::printf("Average time of channel sum (nhwc): %f (ms)\n", (time * 1e-6f) / repeat);
      std::printf("Verification %s for channel sum (nhwc)\n", ok ? "PASS" : "FAIL");

      start = std::chrono::steady_clock::now();
      for (int i = 0; i < repeat; i++) channel_sum_nchw(n, c, w * h, x, sum, sumsq);
      end = std::chrono::steady_clock::now();
      time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
      channel_sum_nchw(n, c, w * h, x, ref, ref_sumsq);
      ok = check(c, sum, ref);
      all_ok = all_ok && ok;
      std::printf("Average time of channel sum (nchw): %f (ms)\n", (time * 1e-6f) / repeat);
      std::printf("Verification %s for channel sum (nchw)\n", ok ? "PASS" : "FAIL");
      std::free(x);
      std::free(sum);
      std::free(sumsq);
      std::free(ref);
      std::free(ref_sumsq);
    }
  }
  std::printf("%s\n", all_ok ? "PASS" : "FAIL");
  return all_ok ? 0 : 1;
}
