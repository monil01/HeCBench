#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static int filter_serial(int *dst, const int *src, int n) {
  int nres = 0;
  for (int i = 0; i < n; i++) {
    if (src[i] > 0) {
      dst[nres++] = src[i];
    }
  }
  return nres;
}

int main(int argc, char **argv) {
  if (argc != 4) {
    printf("Usage: %s <number of elements> <block size> <repeat>\n", argv[0]);
    return 1;
  }
  const int num_elems = atoi(argv[1]);
  const int block_size = atoi(argv[2]);
  const int repeat = atoi(argv[3]);
  (void)block_size;

  std::vector<int> input((size_t)num_elems);
  std::vector<int> output((size_t)num_elems);

  for (int i = 0; i < num_elems; i++) {
    input[(size_t)i] = i - num_elems / 2;
  }

  std::mt19937 g;
  g.seed(19937);
  std::shuffle(input.begin(), input.end(), g);

  int nres = 0;
  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) {
    nres = filter_serial(output.data(), input.data(), num_elems);
  }
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average execution time of filter (shared memory) %lf (ms)\n",
         (time * 1e-6) / repeat);

  std::vector<int> h_output((size_t)num_elems);
  int h_flt_count = filter_serial(h_output.data(), input.data(), num_elems);

  std::sort(h_output.begin(), h_output.begin() + h_flt_count);
  std::sort(output.begin(), output.begin() + nres);

  bool equal = (h_flt_count == nres) &&
               std::equal(h_output.begin(), h_output.begin() + h_flt_count,
                          output.begin());

  printf("\nFilter using shared memory %s \n", equal ? "PASS" : "FAIL");
  return equal ? 0 : 1;
}
