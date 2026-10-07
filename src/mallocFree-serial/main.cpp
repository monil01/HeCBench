#include <chrono>
#include <cstdio>
#include <cstdlib>

#define NUM_SIZE 19
#define NUM_ITER 500

#define Clock() std::chrono::steady_clock::now()

static void valSet(int *A, int val, size_t size) {
  size_t len = size / sizeof(int);
  for (size_t i = 0; i < len; i++) {
    A[i] = val;
  }
}

static void setup(size_t *size, int &num, int **pA, const size_t totalGlobalMem) {
  for (int i = 0; i < num; i++) {
    size[i] = (size_t)1 << (i + 6);
    if ((NUM_ITER + 1) * size[i] > totalGlobalMem) {
      num = i;
      break;
    }
  }
  *pA = (int *)malloc(size[num - 1]);
  if (*pA != nullptr) {
    valSet(*pA, 1, size[num - 1]);
  }
}

static void testInit(size_t size) {
  printf("Initial allocation and deallocation\n");

  auto start = Clock();
  int *Ad = (int *)malloc(size);
  auto end = Clock();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("malloc(%zu) takes %lf us\n", size, time * 1e-3);

  start = Clock();
  free(Ad);
  end = Clock();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("free(%zu) takes %lf us\n", size, time * 1e-3);
  printf("\n");
}

int main(int argc, char *argv[]) {
  if (argc != 2) {
    printf("Usage: %s <total global memory size in bytes>\n", argv[0]);
    return 1;
  }

  const size_t totalGlobalMem = (size_t)atoll(argv[1]);

  size_t size[NUM_SIZE] = {0};
  int *Ad[NUM_ITER] = {nullptr};

  int num = NUM_SIZE;
  int *A = nullptr;
  setup(size, num, &A, totalGlobalMem);
  if (num <= 0 || A == nullptr) {
    printf("Requested memory budget is too small\n");
    return 1;
  }

  testInit(size[0]);

  for (int i = 0; i < num; i++) {
    auto start = Clock();
    for (int j = 0; j < NUM_ITER; j++) {
      Ad[j] = (int *)malloc(size[i]);
      if (Ad[j] != nullptr) {
        Ad[j][0] = j;
      }
    }
    auto end = Clock();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    printf("malloc(%zu) takes %lf us\n", size[i], time * 1e-3 / NUM_ITER);

    start = Clock();
    for (int j = 0; j < NUM_ITER; j++) {
      free(Ad[j]);
      Ad[j] = nullptr;
    }
    end = Clock();
    time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    printf("free(%zu) takes %lf us\n", size[i], time * 1e-3 / NUM_ITER);
  }

  free(A);
  return 0;
}
