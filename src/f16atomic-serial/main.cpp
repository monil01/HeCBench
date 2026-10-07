#include <assert.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define BLOCK_SIZE 256

static uint16_t float_to_bfloat16(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return (uint16_t)(bits >> 16);
}

static float bfloat16_to_float(uint16_t value) {
  uint32_t bits = ((uint32_t)value) << 16;
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

static uint16_t half_to_bits(_Float16 value) {
  uint16_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

static void f16AtomicOnGlobalMem(_Float16 *result, int n) {
  const _Float16 zero = (_Float16)0.0f;
  const _Float16 one = (_Float16)1.0f;

  for (int tid = 0; tid < n; tid++) {
    int i = tid % BLOCK_SIZE;
    result[2 * i + 0] += zero;
    result[2 * i + 1] += one;
  }
}

static void bf16AtomicOnGlobalMem(uint16_t *result, int n) {
  const float zero = 0.0f;
  const float one = 1.0f;

  for (int tid = 0; tid < n; tid++) {
    int i = tid % BLOCK_SIZE;
    float even = bfloat16_to_float(result[2 * i + 0]) + zero;
    float odd = bfloat16_to_float(result[2 * i + 1]) + one;
    result[2 * i + 0] = float_to_bfloat16(even);
    result[2 * i + 1] = float_to_bfloat16(odd);
  }
}

static void atomicCostFp16(int nelems, int repeat) {
  int result_size = BLOCK_SIZE * 2;
  size_t result_size_bytes = sizeof(_Float16) * result_size;
  _Float16 *result = (_Float16 *)std::malloc(result_size_bytes);
  if (result == nullptr) {
    std::printf("result allocation failed\n");
    return;
  }

  for (int i = 0; i < result_size; i++) {
    result[i] = (_Float16)0.0f;
  }

  f16AtomicOnGlobalMem(result, nelems / 2);

  std::printf("Print the first two elements in HEX: 0x%04x 0x%04x\n",
              half_to_bits(result[0]), half_to_bits(result[1]));
  std::printf("Print the first two elements in FLOAT32: %f %f\n\n",
              (float)result[0], (float)result[1]);

  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) {
    f16AtomicOnGlobalMem(result, nelems / 2);
  }
  auto end = std::chrono::steady_clock::now();
  auto time =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average execution time of 16-bit floating-point atomic add on "
              "global memory: %f (us)\n",
              time * 1e-3f / repeat);

  std::free(result);
}

static void atomicCostBf16(int nelems, int repeat) {
  int result_size = BLOCK_SIZE * 2;
  size_t result_size_bytes = sizeof(uint16_t) * result_size;
  uint16_t *result = (uint16_t *)std::malloc(result_size_bytes);
  if (result == nullptr) {
    std::printf("result allocation failed\n");
    return;
  }

  for (int i = 0; i < result_size; i++) {
    result[i] = 0;
  }

  bf16AtomicOnGlobalMem(result, nelems / 2);

  std::printf("Print the first two elements in HEX: 0x%04x 0x%04x\n",
              result[0], result[1]);
  std::printf("Print the first two elements in FLOAT32: %f %f\n\n",
              bfloat16_to_float(result[0]), bfloat16_to_float(result[1]));

  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) {
    bf16AtomicOnGlobalMem(result, nelems / 2);
  }
  auto end = std::chrono::steady_clock::now();
  auto time =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average execution time of 16-bit floating-point atomic add on "
              "global memory: %f (us)\n",
              time * 1e-3f / repeat);

  std::free(result);
}

int main(int argc, char *argv[]) {
  if (argc != 3) {
    std::printf("Usage: %s <N> <repeat>\n", argv[0]);
    std::printf("N: total number of elements (a multiple of 2)\n");
    return 1;
  }

  const int nelems = std::atoi(argv[1]);
  const int repeat = std::atoi(argv[2]);

  assert(nelems > 0 && (nelems % 2) == 0);

  std::printf("\nFP16 atomic add\n");
  atomicCostFp16(nelems, repeat);

  std::printf("\nBF16 atomic add\n");
  atomicCostBf16(nelems, repeat);

  return 0;
}
