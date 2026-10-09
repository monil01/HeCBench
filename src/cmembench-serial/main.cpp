#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#define VECTOR_SIZE 1024

struct Int2 {
  int x;
  int y;
};

struct Int4 {
  int x;
  int y;
  int z;
  int w;
};

template <class T>
static T init_vector(int) {
  return T{};
}

template <>
int init_vector<int>(int v) {
  return v;
}

template <>
Int2 init_vector<Int2>(int v) {
  return Int2{v, v};
}

template <>
Int4 init_vector<Int4>(int v) {
  return Int4{v, v, v, v};
}

template <class T>
static int reduce_vector(T) {
  return 0;
}

template <>
int reduce_vector<int>(int v) {
  return v;
}

template <>
int reduce_vector<Int2>(Int2 v) {
  return v.x + v.y;
}

template <>
int reduce_vector<Int4>(Int4 v) {
  return v.x + v.y + v.z + v.w;
}

template <class T>
static void add_vector(T&, const T&) {
}

template <>
void add_vector<int>(int& target, const int& v) {
  target += v;
}

template <>
void add_vector<Int2>(Int2& target, const Int2& v) {
  target.x += v.x;
  target.y += v.y;
}

template <>
void add_vector<Int4>(Int4& target, const Int4& v) {
  target.x += v.x;
  target.y += v.y;
  target.z += v.z;
  target.w += v.w;
}

template <class T>
static T load_vector(const std::vector<int>&, int) {
  return T{};
}

template <>
int load_vector<int>(const std::vector<int>& data, int element_index) {
  return data[static_cast<std::size_t>(element_index)];
}

template <>
Int2 load_vector<Int2>(const std::vector<int>& data, int element_index) {
  const std::size_t offset = static_cast<std::size_t>(element_index * 2);
  return Int2{data[offset], data[offset + 1]};
}

template <>
Int4 load_vector<Int4>(const std::vector<int>& data, int element_index) {
  const std::size_t offset = static_cast<std::size_t>(element_index * 4);
  return Int4{data[offset], data[offset + 1], data[offset + 2],
              data[offset + 3]};
}

template <class T>
static int benchmark_constant(const std::vector<int>& constant_data) {
  T sum = init_vector<T>(0);

  constexpr int width = static_cast<int>(sizeof(T) / sizeof(int));
  for (int i = 0; i < 4; i++) {
    for (int j = 0; j < VECTOR_SIZE / width; j += 4) {
      add_vector(sum, load_vector<T>(constant_data, j + i));
    }
  }

  return reduce_vector(sum);
}

template <typename T>
static int test_case(const std::vector<int>& a, int repeat) {
  int c = 0;
  long long checksum = 0;

  for (int i = 0; i < repeat; i++) {
    c = benchmark_constant<T>(a);
    checksum += c;
  }

  checksum = 0;
  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) {
    c = benchmark_constant<T>(a);
    checksum += c;
  }
  const auto end = std::chrono::steady_clock::now();
  const auto time =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
          .count();

  const bool ok = c == VECTOR_SIZE &&
                  checksum == static_cast<long long>(VECTOR_SIZE) * repeat;
  std::printf("%s\t", ok ? "PASS" : "FAIL");
  std::printf(
      "Average kernel execution time (memory access width = %zu bytes): "
      "%f ms\n",
      sizeof(T), time * 1e-6 / static_cast<double>(repeat));
  return ok ? 0 : 1;
}

static int parse_repeat(const char* text) {
  char* end = nullptr;
  const long value = std::strtol(text, &end, 10);
  if (end == text || *end != '\0' || value <= 0 ||
      value > std::numeric_limits<int>::max()) {
    return -1;
  }
  return static_cast<int>(value);
}

int main(int argc, char* argv[]) {
  if (argc != 2) {
    std::printf("Constant memory bandwidth microbenchmark\n");
    std::printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }

  const int repeat = parse_repeat(argv[1]);
  if (repeat <= 0) {
    std::printf("repeat must be a positive integer\n");
    return 1;
  }

  std::vector<int> v(VECTOR_SIZE, 1);

  int failures = 0;
  failures += test_case<int>(v, repeat);
  failures += test_case<Int2>(v, repeat);
  failures += test_case<Int4>(v, repeat);

  return failures == 0 ? 0 : 1;
}
