#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include <cmath>
#include <climits>
#include "../bincount-cuda/reference.h"

template <typename input_t, typename IndexType>
static IndexType getBin(input_t v, input_t minvalue, input_t maxvalue,
                        IndexType nbins) {
  IndexType bin = (v - minvalue) * nbins / (maxvalue - minvalue);
  if (bin == nbins) bin--;
  return bin;
}

template <typename output_t, typename input_t, typename IndexType>
void bincount(output_t *output, const input_t *input, IndexType nbins,
              input_t minvalue, input_t maxvalue, IndexType input_size) {
  for (IndexType i = 0; i < input_size; i++) {
    const auto v = input[i];
    if (v >= minvalue && v <= maxvalue) {
      const IndexType bin =
          getBin<input_t, IndexType>(v, minvalue, maxvalue, nbins);
      output[bin] += 1;
    }
  }
}

template <typename output_t, typename input_t, typename IndexType>
bool eval(IndexType input_size, int repeat) {
  bool all_ok = true;
  std::vector<input_t> input(input_size);

  std::default_random_engine generator(123);
  std::normal_distribution<input_t> distribution(5.0, 2.0);
  for (IndexType i = 0; i < input_size; i++) input[i] = distribution(generator);

  auto min_iter = std::min_element(input.begin(), input.end());
  auto max_iter = std::max_element(input.begin(), input.end());
  input_t input_minvalue = *min_iter;
  input_t input_maxvalue = *max_iter;
  if (!std::isfinite(input_minvalue) || !std::isfinite(input_maxvalue) ||
      !(input_minvalue < input_maxvalue)) return false;
  printf("Input min, max values: (%f %f)\n", (float)input_minvalue,
         (float)input_maxvalue);

  const int maxSharedMemory = 49152;
  printf("Emulated source shared-bin budget in bytes: %d\n",
         maxSharedMemory);

  for (IndexType nbins = 768; nbins <= 768 * 32; nbins = nbins * 2) {
    printf("\nNumber of bins: %d\n", nbins);
    IndexType sharedMem = nbins * sizeof(output_t);
    IndexType output_size = nbins;

    std::vector<output_t> output(output_size);
    std::vector<output_t> output_r(output_size);
    reference<output_t, input_t, IndexType>(
        output_r.data(), input.data(), nbins, input_minvalue, input_maxvalue,
        input_size, output_size, repeat);

    printf("bincount using global atomics\n");
    std::fill(output.begin(), output.end(), 0);
    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < repeat; i++) {
      bincount<output_t, input_t, IndexType>(output.data(), input.data(), nbins,
                                             input_minvalue, input_maxvalue,
                                             input_size);
    }
    auto end = std::chrono::steady_clock::now();
    auto time =
        std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
            .count();
    printf("Average execution time of bincount kernel: %f (us)\n",
           (time * 1e-3f) / repeat);
    int status =
        std::memcmp(output.data(), output_r.data(), output_size * sizeof(output_t));
    all_ok = all_ok && status == 0;
    printf("%s\n", status ? "FAIL" : "PASS");

    if (sharedMem <= maxSharedMemory) {
      printf("\n");
      printf("bincount using global and local atomics\n");
      std::fill(output.begin(), output.end(), 0);
      start = std::chrono::steady_clock::now();
      for (int i = 0; i < repeat; i++) {
        bincount<output_t, input_t, IndexType>(output.data(), input.data(),
                                               nbins, input_minvalue,
                                               input_maxvalue, input_size);
      }
      end = std::chrono::steady_clock::now();
      time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
                 .count();
      printf("Average execution time of bincount kernel: %f (us)\n",
             (time * 1e-3f) / repeat);
      status = std::memcmp(output.data(), output_r.data(),
                           output_size * sizeof(output_t));
      all_ok = all_ok && status == 0;
    printf("%s\n", status ? "FAIL" : "PASS");
    }
  }
  return all_ok;
}

int main(int argc, char *argv[]) {
  if (argc != 3) {
    printf("Usage: %s <number of elements> <repeat>\n", argv[0]);
    return 1;
  }
  const int n = atoi(argv[1]);
  const int repeat = atoi(argv[2]);

  if (n < 2 || repeat <= 0 || (long long)n * repeat > INT_MAX) return 1;
  return eval<int, float, int>(n, repeat) ? 0 : 1;
}
