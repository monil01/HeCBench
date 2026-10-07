/*
   Serial reference for the 1D stencil benchmark.
*/

#include <chrono>
#include <cstdio>
#include <cstdlib>

#define RADIUS 7
#define BLOCK_SIZE 256

int main(int argc, char *argv[]) {
  if (argc != 3) {
    std::printf("Usage: %s <length> <repeat>\n", argv[0]);
    std::printf("length is a multiple of %d\n", BLOCK_SIZE);
    return 1;
  }

  const int length = std::atoi(argv[1]);
  const int repeat = std::atoi(argv[2]);
  const int size = length;
  const int pad_size = length + RADIUS;

  if (length <= 0 || repeat <= 0 || (length % BLOCK_SIZE) != 0) {
    std::printf("length must be a positive multiple of %d and repeat > 0\n",
                BLOCK_SIZE);
    return 1;
  }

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
    for (int base = 0; base < length; base += BLOCK_SIZE) {
      int temp[BLOCK_SIZE + 2 * RADIUS];

      for (int j = 0; j < BLOCK_SIZE; ++j) {
        int gindex = base + j;
        temp[j + RADIUS] = a[gindex];
        if (j < RADIUS) {
          temp[j] = (gindex < RADIUS) ? 0 : a[gindex - RADIUS];
          temp[j + RADIUS + BLOCK_SIZE] = a[gindex + BLOCK_SIZE];
        }
      }

      for (int j = 0; j < BLOCK_SIZE; ++j) {
        int result = 0;
        for (int offset = -RADIUS; offset <= RADIUS; ++offset) {
          result += temp[j + RADIUS + offset];
        }
        b[base + j] = result;
      }
    }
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
  std::free(a);
  std::free(b);
  return ok ? 0 : 1;
}
