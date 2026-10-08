#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>

static bool run_case(int repeat, unsigned int cache_size, int max_item_size, unsigned int max_batch_size)
{
  const unsigned int num_layers = 8;
  const size_t elem_size = sizeof(unsigned long long);
  unsigned long long *indices = (unsigned long long *)std::malloc((size_t)cache_size * elem_size);
  if (!indices) return false;
  bool all_ok = true;
  for (int item_size = 2; item_size <= max_item_size; item_size *= 2) {
    size_t kvc_size = (size_t)num_layers * cache_size * item_size;
    unsigned long long *k_cache = (unsigned long long *)std::malloc(kvc_size * elem_size);
    unsigned long long *v_cache = (unsigned long long *)std::malloc(kvc_size * elem_size);
    unsigned long long *rk_cache = (unsigned long long *)std::malloc(kvc_size * elem_size);
    unsigned long long *rv_cache = (unsigned long long *)std::malloc(kvc_size * elem_size);
    if (!k_cache || !v_cache || !rk_cache || !rv_cache) return false;
    for (unsigned int batch_size = 1; batch_size <= max_batch_size; batch_size *= 2) {
      if (cache_size < batch_size) continue;
      size_t hxd_size = (size_t)num_layers * item_size;
      size_t kv_size = (size_t)num_layers * batch_size * item_size;
      unsigned long long *k = (unsigned long long *)std::malloc(kv_size * elem_size);
      unsigned long long *v = (unsigned long long *)std::malloc(kv_size * elem_size);
      if (!k || !v) return false;
      std::memset(k_cache, 0, kvc_size * elem_size);
      std::memset(v_cache, 0, kvc_size * elem_size);
      std::memset(rk_cache, 0, kvc_size * elem_size);
      std::memset(rv_cache, 0, kvc_size * elem_size);
      std::mt19937 gen(123);
      std::iota(indices, indices + cache_size, 0ULL);
      std::shuffle(indices, indices + cache_size, gen);
      std::normal_distribution<float> dist(0.0f, 1.0f);
      for (size_t i = 0; i < kv_size; i++) {
        k[i] = (unsigned long long)(dist(gen) * (float)kv_size);
        v[i] = (unsigned long long)(dist(gen) * (float)kv_size);
      }
      for (unsigned int i = 0; i < batch_size; i++) {
        for (size_t j = 0; j < hxd_size; j++) {
          rk_cache[indices[i] * hxd_size + j] = k[(size_t)i * hxd_size + j];
          rv_cache[indices[i] * hxd_size + j] = v[(size_t)i * hxd_size + j];
        }
      }
      std::printf("item size %4d, batch size %6u : ", item_size, batch_size);
      auto start = std::chrono::steady_clock::now();
      for (int r = 0; r < repeat; r++) {
        for (unsigned int i = 0; i < batch_size; i++) {
          for (size_t j = 0; j < hxd_size; j++) {
            k_cache[indices[i] * hxd_size + j] = k[(size_t)i * hxd_size + j];
            v_cache[indices[i] * hxd_size + j] = v[(size_t)i * hxd_size + j];
          }
        }
      }
      auto end = std::chrono::steady_clock::now();
      long ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
      std::printf("Average execution time of store cache kernel: %f (us)\n", ns * 1e-3f / repeat);
      bool ok = std::memcmp(rk_cache, k_cache, kvc_size * elem_size) == 0 &&
                std::memcmp(rv_cache, v_cache, kvc_size * elem_size) == 0;
      std::printf("%s\n", ok ? "PASS" : "FAIL");
      if (!ok) all_ok = false;
      std::free(k); std::free(v);
    }
    std::free(k_cache); std::free(v_cache); std::free(rk_cache); std::free(rv_cache);
  }
  std::free(indices);
  return all_ok;
}

int main(int argc, char **argv)
{
  if (argc != 2 && argc != 5) {
    std::printf("Usage: %s <repeat> [cache_size max_item_size max_batch_size]\n", argv[0]);
    return 1;
  }
  int repeat = std::atoi(argv[1]);
  unsigned int cache_size = (argc == 5) ? (unsigned int)std::strtoul(argv[2], 0, 10) : 262144U;
  int max_item_size = (argc == 5) ? std::atoi(argv[3]) : 1024;
  unsigned int max_batch_size = (argc == 5) ? (unsigned int)std::strtoul(argv[4], 0, 10) : 16384U;
  if (repeat <= 0 || cache_size == 0 || max_item_size < 2 || max_batch_size == 0) return 1;
  bool ok = run_case(repeat, cache_size, max_item_size, max_batch_size);
  return ok ? 0 : 1;
}
