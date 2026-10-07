#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>

#define NUM_SIZE 16

void setup(size_t *size) {
  for (int i = 0; i < NUM_SIZE; i++) {
    size[i] = 1 << (i + 6);
  }
}

void valSet(int* A, int val, size_t size) {
  size_t len = size / sizeof(int);
  for (size_t i = 0; i < len; i++) {
    A[i] = val;
  }
}

bool checkValue(const int* A, int val, size_t size) {
  size_t len = size / sizeof(int);
  for (size_t i = 0; i < len; i++) {
    if (A[i] != val) return false;
  }
  return true;
}

int main(int argc, char* argv[]) {
  if (argc != 2) {
    std::cerr << "Usage: " << argv[0] << " <repeat>\n";
    return 1;
  }
  const int repeat = atoi(argv[1]);
  if (repeat <= 0) {
    std::cerr << "Repeat must be positive\n";
    return 1;
  }

  size_t size[NUM_SIZE];
  bool ok = true;

  setup(size);
  for (int i = 0; i < NUM_SIZE; i++) {
    int* A = (int*)malloc(size[i]);
    int* B = (int*)malloc(size[i]);
    if (A == nullptr || B == nullptr) {
      std::cerr << "Host memory allocation failed\n";
      free(A);
      free(B);
      return -1;
    }

    valSet(A, 1, size[i]);
    valSet(B, 0, size[i]);

    for (int j = 0; j < repeat; j++) {
      memcpy(B, A, size[i]);
    }

    auto start = std::chrono::steady_clock::now();
    for (int j = 0; j < repeat; j++) {
      memcpy(B, A, size[i]);
    }
    auto end = std::chrono::steady_clock::now();
    auto timeForward = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

    ok &= checkValue(B, 1, size[i]);

    for (int j = 0; j < repeat; j++) {
      memcpy(A, B, size[i]);
    }

    start = std::chrono::steady_clock::now();
    for (int j = 0; j < repeat; j++) {
      memcpy(A, B, size[i]);
    }
    end = std::chrono::steady_clock::now();
    auto timeBackward = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

    ok &= checkValue(A, 1, size[i]);

    std::cout << "Copy " << size[i] << " bytes forward takes "
              << (timeForward * 1e-3f) / repeat <<  " us" << std::endl;
    std::cout << "Copy " << size[i] << " bytes backward takes "
              << (timeBackward * 1e-3f) / repeat <<  " us" << std::endl;
    std::cout << "Timing gap in nanoseconds per byte: "
              << (float)std::abs(timeForward - timeBackward) / (repeat * size[i])
              << std::endl << std::endl;

    free(A);
    free(B);
  }

  std::cout << (ok ? "PASS" : "FAIL") << std::endl;
  return ok ? 0 : 1;
}
