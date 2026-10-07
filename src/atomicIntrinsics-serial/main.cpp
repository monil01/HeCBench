#include <chrono>
#include <cstdio>
#include <cstdlib>

template <class T>
static T serial_min(T a, T b)
{
  return (a < b) ? a : b;
}

template <class T>
static T serial_max(T a, T b)
{
  return (a > b) ? a : b;
}

template <class T>
static void computeGold(T *data, const size_t len)
{
  bool ok = true;
  T val = 0;

  for (size_t i = 0; i < len; ++i) {
    val += (T)10;
  }
  ok = ok && (val == data[0]);

  val = 0;
  for (size_t i = 0; i < len; ++i) {
    val -= (T)10;
  }
  ok = ok && (val == data[1]);

  val = (T)(-256);
  for (size_t i = 0; i < len; ++i) {
    val = serial_max(val, (T)i);
  }
  ok = ok && (val == data[2]);

  val = (T)256;
  for (size_t i = 0; i < len; ++i) {
    val = serial_min(val, (T)i);
  }
  ok = ok && (val == data[3]);

  val = (T)0xff;
  for (size_t i = 0; i < len; ++i) {
    val &= (T)(2 * i + 7);
  }
  ok = ok && (val == data[4]);

  val = 0;
  for (size_t i = 0; i < len; ++i) {
    val |= (T)(1 << i);
  }
  ok = ok && (val == data[5]);

  val = (T)0xff;
  for (size_t i = 0; i < len; ++i) {
    val ^= (T)i;
  }
  ok = ok && (val == data[6]);

  val = 0;
  for (size_t i = 0; i < len; ++i) {
    val = (val >= (T)17) ? (T)0 : (T)(val + 1);
  }
  ok = ok && (val == data[7]);

  val = 0;
  for (size_t i = 0; i < len; ++i) {
    val = ((val == (T)0) || (val > (T)137)) ? (T)137 : (T)(val - 1);
  }
  ok = ok && (val == data[8]);

  std::printf("%s\n", ok ? "PASS" : "FAIL");
}

template <class T>
static void testKernelSerial(T *data, size_t len)
{
  for (size_t tid = 0; tid < len; ++tid) {
    data[0] += (T)10;
    data[1] -= (T)10;
    data[2] = serial_max(data[2], (T)tid);
    data[3] = serial_min(data[3], (T)tid);
    data[4] &= (T)(2 * tid + 7);
    data[5] |= (T)(1 << tid);
    data[6] ^= (T)tid;

    unsigned int inc = (unsigned int)data[7];
    data[7] = (T)((inc >= 17U) ? 0U : inc + 1U);

    unsigned int dec = (unsigned int)data[8];
    data[8] = (T)(((dec == 0U) || (dec > 137U)) ? 137U : dec - 1U);
  }
}

template <class T>
static void testcase(const int num, const int repeat)
{
  const size_t len = 1UL << num;
  const unsigned int numThreads = 256;
  const unsigned int numBlocks = (unsigned int)((len + numThreads - 1) / numThreads);
  const size_t checked_len = (size_t)numThreads * numBlocks;
  const T initial[] = {0, 0, (T)-256, 256, 255, 0, 255, 0, 0};
  T data[9] = {};

  for (int i = 0; i < repeat; ++i) {
    for (int j = 0; j < 9; ++j) {
      data[j] = initial[j];
    }
    testKernelSerial(data, len);
  }

  computeGold<T>(data, checked_len);

  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; ++i) {
    testKernelSerial(data, len);
  }
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average kernel execution time: %f (us)\n", (time * 1e-3f) / repeat);
}

int main(int argc, char **argv)
{
  if (argc != 3) {
    std::printf("Usage: %s <number of atomic operations> <repeat>\n", argv[0]);
    return 1;
  }

  const int num = std::atoi(argv[1]);
  const int repeat = std::atoi(argv[2]);
  testcase<int>(num, repeat);
  testcase<unsigned int>(num, repeat);
  return 0;
}
