#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

template <typename T>
void eval_remap(const int N, const int repeat) {
  std::vector<T> input(N);

#ifdef EXAMPLE
  input[0] = 1; input[1] = 3; input[2] = 5;
  input[3] = 1; input[4] = 5; input[5] = 7;
  input[6] = 9;
#else
  std::srand(123);
  for (int i = 0; i < N; i++) {
    input[i] = std::rand() % N;
  }
#endif

  std::vector<int> output(N);

  long seq_time = 0;
  long sort_time = 0;
  long unique_time = 0;
  long kernel_time = 0;
  long copy_time = 0;
  long alloc_time = 0;
  long dealloc_time = 0;

  auto offload_start = std::chrono::steady_clock::now();

  for (int rep = 0; rep < repeat; rep++) {
    auto start = std::chrono::steady_clock::now();

    std::vector<T> work_input(input);
    std::vector<int> order1(N);
    std::vector<int> order2(N);

    auto end = std::chrono::steady_clock::now();
    alloc_time += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

    start = std::chrono::steady_clock::now();
    end = std::chrono::steady_clock::now();
    copy_time += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

    start = std::chrono::steady_clock::now();

    std::iota(order1.begin(), order1.end(), 0);
    std::iota(order2.begin(), order2.end(), 0);

    end = std::chrono::steady_clock::now();
    seq_time += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

    start = std::chrono::steady_clock::now();

    std::stable_sort(order1.begin(), order1.end(), [&](const int a, const int b) {
      if (work_input[a] != work_input[b]) return work_input[a] < work_input[b];
      return a < b;
    });
    std::vector<T> sorted_input(N);
    for (int i = 0; i < N; i++) {
      sorted_input[i] = work_input[order1[i]];
    }
    work_input.swap(sorted_input);

    end = std::chrono::steady_clock::now();
    sort_time += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

    start = std::chrono::steady_clock::now();

    int K = 0;
    if (N > 0) {
      order2[K++] = 0;
      for (int i = 1; i < N; i++) {
        if (work_input[i] != work_input[i - 1]) {
          order2[K++] = i;
        }
      }
    }

    end = std::chrono::steady_clock::now();
    unique_time += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

    if (rep == 0) {
      std::printf("Percentage of unique elements: %.1f %%\n", static_cast<float>(K) * 100 / N);
    }

    start = std::chrono::steady_clock::now();

    for (int i = 0; i < K; i++) {
      int idx = order2[i];
      output[order1[idx]] = i;
      for (idx++; idx < N && (i == K - 1 || idx != order2[i + 1]); idx++) {
        output[order1[idx]] = i;
      }
    }

    end = std::chrono::steady_clock::now();
    kernel_time += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

    start = std::chrono::steady_clock::now();
    end = std::chrono::steady_clock::now();
    dealloc_time += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  }

  auto offload_end = std::chrono::steady_clock::now();
  auto offload_time = std::chrono::duration_cast<std::chrono::nanoseconds>(offload_end - offload_start).count();

  std::printf("Average serial total time: %f (s)\n", offload_time * 1e-9f / repeat);
  std::printf("Average execution time of memory allocation : %f (us)\n", (alloc_time * 1e-3f) / repeat);
  std::printf("Average execution time of memory deallocation : %f (us)\n", (dealloc_time * 1e-3f) / repeat);
  std::printf("Average execution time of data copy : %f (us)\n", (copy_time * 1e-3f) / repeat);
  std::printf("Average execution time of serial sequence : %f (us)\n", (seq_time * 1e-3f) / repeat);
  std::printf("Average execution time of serial sort-by-key : %f (us)\n", (sort_time * 1e-3f) / repeat);
  std::printf("Average execution time of serial unique-by-key : %f (us)\n", (unique_time * 1e-3f) / repeat);
  std::printf("Average execution time of remap kernel: %f (us)\n", (kernel_time * 1e-3f) / repeat);

  int cs1 = 0;
  int cs2 = 0;
  for (int i = 0; i < N - 1; i++) {
    cs1 ^= output[i] - output[i + 1];
  }
  for (int i = 0; i < N; i++) {
    cs2 ^= output[i];
  }
  std::printf("Checksum: %d %d\n", cs1, cs2);

#ifdef EXAMPLE
  for (int i = 0; i < N; i++) {
    std::printf("%d ", output[i]);
  }
  std::printf("\n");
#endif
}

int main(int argc, char* argv[]) {
  if (argc != 3) {
    std::printf("Usage: %s <number of elements> <repeat>\n", argv[0]);
    return 1;
  }

#ifdef EXAMPLE
  const int N = 7;
#else
  const int N = std::atoi(argv[1]);
#endif
  const int repeat = std::atoi(argv[2]);

  if (N <= 0 || repeat <= 0) {
    std::printf("number of elements and repeat must be positive\n");
    return 1;
  }

  for (int i = 0; i < 2; i++) {
    std::printf("\nRun %d\n", i);
    eval_remap<int>(N, repeat);
  }

  return 0;
}
