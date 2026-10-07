#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>

typedef unsigned char uchar;

template <typename Td, typename Ts>
static bool convert(int nelems, int niters)
{
  Ts *src = (Ts*)std::malloc((size_t)nelems * sizeof(Ts));
  Td *dst = (Td*)std::malloc((size_t)nelems * sizeof(Td));
  if (!src || !dst) {
    std::free(src);
    std::free(dst);
    return false;
  }

  for (int i = 0; i < nelems; i++) {
    src[i] = (Ts)((i % 31) - 15);
    dst[i] = (Td)0;
  }

  for (int i = 0; i < nelems; i++) {
    dst[i] = static_cast<Td>(src[i]);
  }

  auto start = std::chrono::high_resolution_clock::now();
  for (int iter = 0; iter < niters; iter++) {
    for (int i = 0; i < nelems; i++) {
      dst[i] = static_cast<Td>(src[i]);
    }
  }
  auto end = std::chrono::high_resolution_clock::now();

  bool ok = true;
  for (int i = 0; i < nelems; i++) {
    if (dst[i] != static_cast<Td>(src[i])) {
      ok = false;
      break;
    }
  }

  double time = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() /
                niters / 1.0e6;
  double size = (double)(sizeof(Td) + sizeof(Ts)) * nelems / 1e9;
  std::printf("size(GB):%.2f, average time(sec):%f, BW:%f\n",
              size, time, time > 0.0 ? size / time : 0.0);

  std::free(src);
  std::free(dst);
  return ok;
}

int main(int argc, char* argv[])
{
  if (argc != 3) {
    std::printf("Usage: %s <number of elements> <repeat>\n", argv[0]);
    return 1;
  }
  const int nelems = std::atoi(argv[1]);
  const int niters = std::atoi(argv[2]);
  if (nelems <= 0 || niters <= 0) {
    std::printf("Invalid arguments\n");
    return 1;
  }

  bool ok = true;

  std::printf("float -> float\n");
  ok = convert<float, float>(nelems, niters) && ok;
  std::printf("float -> int\n");
  ok = convert<int, float>(nelems, niters) && ok;
  std::printf("float -> char\n");
  ok = convert<char, float>(nelems, niters) && ok;
  std::printf("float -> uchar\n");
  ok = convert<uchar, float>(nelems, niters) && ok;

  std::printf("int -> int\n");
  ok = convert<int, int>(nelems, niters) && ok;
  std::printf("int -> float\n");
  ok = convert<float, int>(nelems, niters) && ok;
  std::printf("int -> char\n");
  ok = convert<char, int>(nelems, niters) && ok;
  std::printf("int -> uchar\n");
  ok = convert<uchar, int>(nelems, niters) && ok;

  std::printf("char -> int\n");
  ok = convert<int, char>(nelems, niters) && ok;
  std::printf("char -> float\n");
  ok = convert<float, char>(nelems, niters) && ok;
  std::printf("char -> char\n");
  ok = convert<char, char>(nelems, niters) && ok;
  std::printf("char -> uchar\n");
  ok = convert<uchar, char>(nelems, niters) && ok;

  std::printf("uchar -> int\n");
  ok = convert<int, uchar>(nelems, niters) && ok;
  std::printf("uchar -> float\n");
  ok = convert<float, uchar>(nelems, niters) && ok;
  std::printf("uchar -> char\n");
  ok = convert<char, uchar>(nelems, niters) && ok;
  std::printf("uchar -> uchar\n");
  ok = convert<uchar, uchar>(nelems, niters) && ok;

  std::printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
