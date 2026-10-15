#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cerrno>
#include <climits>
#include <cstring>
#include "word.h"
#include "kernels.h"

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
static bool computeGold(T *data, const size_t len)
{
  bool ok = true;
  T val = 0;

  for (size_t i = 0; i < len; ++i) {
    val = word(uint32_t(val)+10U,data);
  }
  ok = ok && (val == data[0]);

  val = 0;
  for (size_t i = 0; i < len; ++i) {
    val = word(uint32_t(val)-10U,data);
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
    val = word(uint32_t(val) & uint32_t(2 * i + 7), data);
  }
  ok = ok && (val == data[4]);

  val = 0;
  for (size_t i = 0; i < len; ++i) {
    val = word(uint32_t(val) | source_shift(i),data);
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
  return ok;
}

template <class T>
static bool testcase(const int num, const int repeat, FILE* capture)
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

  bool ok = computeGold<T>(data, checked_len);
  if (capture && std::fwrite(data,sizeof data,1,capture)!=1) return false;

  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; ++i) {
    testKernelSerial(data, len);
  }
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average kernel execution time: %f (us)\n", (time * 1e-3f) / repeat);
  if (capture && std::fwrite(data,sizeof data,1,capture)!=1) return false;
  return ok;
}

int main(int argc, char **argv)
{
  if (argc != 3) {
    std::printf("Usage: %s <number of atomic operations> <repeat>\n", argv[0]);
    return 1;
  }

  char* end=nullptr;
  errno=0;
  long num=std::strtol(argv[1],&end,10);
  if (errno || !*argv[1] || *end || num<8 || num>31) return 1;
  errno=0;
  long repeat=std::strtol(argv[2],&end,10);
  if (errno || !*argv[2] || *end || repeat<1 || repeat>INT_MAX) return 1;
  FILE* capture=nullptr;
  const char* path=std::getenv("ATOMIC_CAPTURE");
  if (path) { capture=std::fopen(path,"wb"); if (!capture) { std::perror(path); return 1; } }
  bool ok=testcase<int>(int(num),int(repeat),capture);
  ok=testcase<unsigned int>(int(num),int(repeat),capture)&&ok;
  if (capture && std::fclose(capture)!=0) ok=false;
  return ok?0:1;
}
