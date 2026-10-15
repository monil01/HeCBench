#include "attention.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cerrno>
#include <climits>
#include <limits>
#include <stdexcept>
#include <vector>
struct Buffer {
  void *p;
  explicit Buffer(size_t bytes) : p(std::malloc(bytes)) {
    if (!p) throw std::bad_alloc();
  }
  ~Buffer() { std::free(p); }
  void *data() { return p; }
};
static bool positive(const char *s, uint64_t maximum, uint64_t *v) {
  if (!*s || *s == '-') return false;
  errno = 0;
  char *end = nullptr;
  unsigned long long x = std::strtoull(s, &end, 10);
  if (errno || end == s || *end || !x || x > maximum) return false;
  *v = x;
  return true;
}
static bool arguments(int argc, char **argv, uint64_t *n, uint32_t *h, uint32_t *d, int *repeat) {
  uint64_t heads, dim, reps;
  if (argc != 5 || !positive(argv[1], UINT64_MAX, n) ||
      !positive(argv[2], UINT32_MAX, &heads) || !positive(argv[3], INT_MAX, &dim) ||
      !positive(argv[4], INT_MAX, &reps) || dim%8 != 0) return false;
  // Both packed source dtypes require complete 16-byte packs; source grid u32.
  const uint64_t max_values = (uint64_t)UINT32_MAX * 128 * 4;
  if (*n > max_values/heads || *n*heads > max_values/dim ||
      *n*heads*dim > std::numeric_limits<size_t>::max()/4) return false;
  *h = (uint32_t)heads; *d = (uint32_t)dim; *repeat = (int)reps;
  return true;
}
static bool compare(int dtype, const void *actual, const void *reference, size_t values,
                    const float *lse, const float *r_lse, size_t rows, const char *stage) {
  size_t errors = 0, nonfinite = 0;
  for (size_t i = 0; i < values; ++i) {
    float a = read_scalar(actual,i,dtype), r = read_scalar(reference,i,dtype);
    // Original native absolute comparison unchanged; supplemental finite gate.
    if (std::fabs(a-r) > 1e-3f) ++errors;
    if (!std::isfinite(a) || !std::isfinite(r)) ++nonfinite;
  }
  for (size_t i = 0; i < rows; ++i) {
    if (std::fabs(lse[i]-r_lse[i]) > 1e-3f) ++errors;
    if (!std::isfinite(lse[i]) || !std::isfinite(r_lse[i])) ++nonfinite;
  }
  bool exact = std::memcmp(actual, reference, values*scalar_size(dtype)) == 0 &&
               std::memcmp(lse, r_lse, rows*sizeof(float)) == 0;
  std::printf("stage=%s values=%zu lse=%zu source_errors=%zu nonfinite=%zu bit_exact=%d\n",
              stage,values,rows,errors,nonfinite,exact);
  return errors == 0 && nonfinite == 0;
}
static void launch(int dtype, uint64_t n, uint32_t heads, uint32_t dim, int repeat) {
  size_t rows = n*heads, values = rows*dim, bytes = values*scalar_size(dtype);
  // Each source input has its own storage and its own full initialization call.
  Buffer p(bytes), s(bytes), out(bytes), ref(bytes);
  std::vector<float> pl(rows), sl(rows), lse(rows), rl(rows);
  const float scale = 1.f / std::sqrt((float)dim);
  const uint64_t seed = 1234;
  fill_data(p.data(), values, -scale, scale, seed, dtype);
  fill_data(s.data(), values, -scale, scale, seed, dtype);
  fill_data(pl.data(), rows, -scale, scale, seed, 0);
  fill_data(sl.data(), rows, -scale, scale, seed, 0);
  source_cpu(dtype, ref.data(), p.data(), s.data(), rl.data(), pl.data(), sl.data(), n, heads, dim);
  const char *capture = std::getenv("ATTENTION_CAPTURE");
  observe(capture,n,heads,dim,dtype,"input","prefix",p.data(),bytes);
  observe(capture,n,heads,dim,dtype,"input","suffix",s.data(),bytes);
  observe(capture,n,heads,dim,dtype,"input","prefix-lse",pl.data(),rows*4);
  observe(capture,n,heads,dim,dtype,"input","suffix-lse",sl.data(),rows*4);
  // Preserve source ordering: all warm variants, then both timed variants.
  bool ok = true;
  for (int variant = dtype == 2 ? 1 : 0; variant < 2; ++variant) {
    for (int i = 0; i < 100; ++i)
      merge_states(dtype,variant,out.data(),p.data(),s.data(),lse.data(),pl.data(),sl.data(),n,heads,dim);
    const char *stage = variant ? "warm1" : "warm0";
    ok = compare(dtype,out.data(),ref.data(),values,lse.data(),rl.data(),rows,stage) && ok;
    observe(capture,n,heads,dim,dtype,stage,"output",out.data(),bytes);
    observe(capture,n,heads,dim,dtype,stage,"lse",lse.data(),rows*4);
  }
  std::printf("%s\n",ok ? "PASS" : "FAIL");
  if (!ok) throw std::runtime_error("native warm source comparison failed");
  for (int variant = dtype == 2 ? 1 : 0; variant < 2; ++variant) {
    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < repeat; ++i)
      merge_states(dtype,variant,out.data(),p.data(),s.data(),lse.data(),pl.data(),sl.data(),n,heads,dim);
    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
    std::printf(variant ? "Average execution time of the kernel2: %f (us)\n" :
                            "Average execution time of the kernel: %f (us)\n", (time*1e-3f)/repeat);
    const char *stage = variant ? "timed1" : "timed0";
    ok = compare(dtype,out.data(),ref.data(),values,lse.data(),rl.data(),rows,stage);
    observe(capture,n,heads,dim,dtype,stage,"output",out.data(),bytes);
    observe(capture,n,heads,dim,dtype,stage,"lse",lse.data(),rows*4);
    uint64_t expected = (uint64_t)100+repeat;
    std::printf("dtype=%d variant=%d physical_calls=%llu expected=%llu\n",dtype,variant,
                (unsigned long long)call_count(dtype,variant),(unsigned long long)expected);
    if (!ok || call_count(dtype,variant) != expected) throw std::runtime_error("native final comparison/count failed");
    std::fflush(stdout);
  }
}
int main(int argc, char **argv) {
  uint64_t n;
  uint32_t heads, dim;
  int repeat;
  if (!arguments(argc,argv,&n,&heads,&dim,&repeat)) {
    std::fprintf(stderr,"Usage: %s <number of tokens> <number of heads> <head size multiple of8> <repeat>\n",argv[0]);
    return 1;
  }
  try {
    std::printf("\n#tokens %llu, #heads %u, head dimension %u\n",(unsigned long long)n,heads,dim);
    for (int dtype = 0; dtype < 3; ++dtype) {
      std::printf("output dtype %s: ",dtype == 0 ? "FP32" : dtype == 1 ? "FP16" : "BF16 (CUDA packed family)");
      launch(dtype,n,heads,dim,repeat);
    }
    std::printf("----------------------------------------------------\n");
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr,"FAIL: %s\n",e.what());
    return 2;
  }
}
