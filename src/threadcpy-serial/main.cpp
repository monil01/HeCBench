#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iostream>

static void copy_base_int(const int* in, int* out, size_t n) {
  for (size_t i = 0; i < n; i++) {
    out[i] = in[i];
  }
}

static void copy_base_short(const short* in, short* out, size_t n) {
  for (size_t i = 0; i < n; i++) {
    out[i] = in[i];
  }
}

static void copy_base_char(const char* in, char* out, size_t n) {
  for (size_t i = 0; i < n; i++) {
    out[i] = in[i];
  }
}

template <typename T, int vec_size>
static void copy_vectorized_equivalent(const T* in, T* out, size_t n) {
  const size_t block_work_size = 256 * vec_size;
  const size_t num_blocks = (n + block_work_size - 1) / block_work_size;
  for (size_t block = 0; block < num_blocks; block++) {
    for (size_t t = 0; t < 256; t++) {
      const size_t index = block * block_work_size + t * vec_size;
      if (index >= n) {
        continue;
      }
      const size_t remaining = n - index;
      const size_t limit = remaining < static_cast<size_t>(vec_size)
                               ? remaining
                               : static_cast<size_t>(vec_size);
      for (size_t i = 0; i < limit; i++) {
        out[index + i] = in[index + i];
      }
    }
  }
}

template <int vec_size, typename scalar_t>
static int test_threads_copy(size_t n, int repeat) {
  scalar_t* in = new scalar_t[n];
  scalar_t* out = new scalar_t[n];
  for (size_t i = 0; i < n; i++) {
    in[i] = static_cast<scalar_t>(
        static_cast<float>(std::rand()) / static_cast<float>(RAND_MAX));
  }

  copy_vectorized_equivalent<scalar_t, vec_size>(in, out, n);
  int status = std::memcmp(out, in, sizeof(scalar_t) * n);
  std::cout << (status ? "FAIL" : "PASS") << std::endl;

  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) {
    if constexpr (sizeof(scalar_t) == sizeof(int)) {
      copy_base_int(reinterpret_cast<const int*>(in), reinterpret_cast<int*>(out), n);
    } else if constexpr (sizeof(scalar_t) == sizeof(short)) {
      copy_base_short(reinterpret_cast<const short*>(in), reinterpret_cast<short*>(out), n);
    } else {
      copy_base_char(reinterpret_cast<const char*>(in), reinterpret_cast<char*>(out), n);
    }
  }
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  float avg_time_ms = time * 1e-6f / repeat;
  const float total_gbytes = 2.0f * n * sizeof(scalar_t) / 1000.0f / 1000.0f;
  std::cout << "Average base kernel execution time (ms):" << avg_time_ms
            << " Throughput:" << total_gbytes / avg_time_ms << " GB/s" << std::endl;

  start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) {
    copy_vectorized_equivalent<scalar_t, vec_size>(in, out, n);
  }
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  avg_time_ms = time * 1e-6f / repeat;
  std::cout << "Average kernel execution time (ms):" << avg_time_ms
            << " Throughput:" << total_gbytes / avg_time_ms << " GB/s" << std::endl;

  delete[] in;
  delete[] out;
  return status ? 2 : 0;
}

int main(int argc, char* argv[]) {
  if (argc != 2 && argc != 3) {
    std::cout << "Usage: " << argv[0] << " <repeat> [elements]" << std::endl;
    return 1;
  }

  const int repeat = std::atoi(argv[1]);
  const size_t numel = argc == 3 ? static_cast<size_t>(std::atoll(argv[2]))
                                 : static_cast<size_t>(1024 * 1024 + 2);
  std::cout << "1GB threads copy test ..." << std::endl;
  std::srand(19937);

  int failures = 0;
  std::cout << "int1: ";
  failures |= test_threads_copy<1, int>(numel, repeat);
  std::cout << "int2: ";
  failures |= test_threads_copy<2, int>(numel, repeat);
  std::cout << "int4: ";
  failures |= test_threads_copy<4, int>(numel, repeat);
  std::cout << "int8: ";
  failures |= test_threads_copy<8, int>(numel, repeat);
  std::cout << "int16: ";
  failures |= test_threads_copy<16, int>(numel, repeat);

  std::cout << "short1: ";
  failures |= test_threads_copy<1, short>(numel * 2, repeat);
  std::cout << "short2: ";
  failures |= test_threads_copy<2, short>(numel * 2, repeat);
  std::cout << "short4: ";
  failures |= test_threads_copy<4, short>(numel * 2, repeat);
  std::cout << "short8: ";
  failures |= test_threads_copy<8, short>(numel * 2, repeat);
  std::cout << "short16: ";
  failures |= test_threads_copy<16, short>(numel * 2, repeat);

  std::cout << "char1: ";
  failures |= test_threads_copy<1, char>(numel * 4, repeat);
  std::cout << "char2: ";
  failures |= test_threads_copy<2, char>(numel * 4, repeat);
  std::cout << "char4: ";
  failures |= test_threads_copy<4, char>(numel * 4, repeat);
  std::cout << "char8: ";
  failures |= test_threads_copy<8, char>(numel * 4, repeat);
  std::cout << "char16: ";
  failures |= test_threads_copy<16, char>(numel * 4, repeat);

  return failures ? 2 : 0;
}
