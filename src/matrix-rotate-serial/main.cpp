#include <chrono>
#include <cstdio>
#include <cstdlib>

static void rotate_matrix(float* matrix, const int n) {
  for (int layer = 0; layer < n / 2; ++layer) {
    const int first = layer;
    const int last = n - 1 - layer;
    for (int i = first; i < last; ++i) {
      const int offset = i - first;

      const float top = matrix[first * n + i];
      matrix[first * n + i] = matrix[(last - offset) * n + first];
      matrix[(last - offset) * n + first] =
          matrix[last * n + (last - offset)];
      matrix[last * n + (last - offset)] = matrix[i * n + last];
      matrix[i * n + last] = top;
    }
  }
}

int main(int argc, char** argv) {
  if (argc != 3) {
    printf("Usage: %s <matrix size> <repeat>\n", argv[0]);
    return 1;
  }

  const int n = atoi(argv[1]);
  const int repeat = atoi(argv[2]);
  const size_t total = (size_t)n * (size_t)n;

  float* serial_res = (float*)malloc(total * sizeof(float));
  float* timed_res = (float*)malloc(total * sizeof(float));
  if (!serial_res || !timed_res) {
    printf("Allocation failed\n");
    free(serial_res);
    free(timed_res);
    return 1;
  }

  for (int i = 0; i < n; i++) {
    for (int j = 0; j < n; j++) {
      serial_res[i * n + j] = timed_res[i * n + j] = (float)(i * n + j);
    }
  }

  for (int i = 0; i < repeat; i++) {
    rotate_matrix(serial_res, n);
  }

  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) {
    rotate_matrix(timed_res, n);
  }
  const auto end = std::chrono::steady_clock::now();
  const auto time =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
          .count();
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

  free(serial_res);
  free(timed_res);
  return 0;
}
