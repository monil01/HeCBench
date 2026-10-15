#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>
#include <climits>
#include <cerrno>
#include <stdexcept>
#include "scan.hpp"

template <typename T>
bool isPowerOf2(T val)
{
  long long v = val;
  return v != 0 && ((v & -v) - v) == 0;
}

template <typename T>
T roundToPowerOf2(T val)
{
  int bytes = sizeof(T);
  val--;
  for (int i = 0; i < bytes; i++) {
    val |= val >> (1 << i);
  }
  val++;
  return val;
}

template <typename T>
int fillRandom(T *arrayPtr, const int width, const int height,
               const T rangeMin, const T rangeMax, unsigned int seed = 123)
{
  if (!arrayPtr) {
    std::cout << "Cannot fill array. NULL pointer." << std::endl;
    return -1;
  }
  if (!seed) {
    seed = static_cast<unsigned int>(time(nullptr));
  }
  srand(seed);
  double range = double(rangeMax - rangeMin) + 1.0;
  for (int i = 0; i < height; i++) {
    for (int j = 0; j < width; j++) {
      int index = i * width + j;
      arrayPtr[index] = rangeMin + T(range * rand() / (RAND_MAX + 1.0));
    }
  }
  return 0;
}

template <typename T>
bool compare(const T *refData, const T *data, const int length,
             const T epsilon = 1e-6)
{
  T error = 0.0;
  T ref = 0.0;
  for (int i = 1; i < length; ++i) {
    T diff = refData[i] - data[i];
    error += diff * diff;
    ref += refData[i] * refData[i];
  }
  T normRef = std::sqrt(static_cast<T>(ref));
  if (std::fabs(static_cast<T>(ref)) < epsilon) {
    return false;
  }
  T normError = std::sqrt(static_cast<T>(error));
  error = normError / normRef;
  return error < epsilon;
}

void scanLargeArraysCPUReference(float *output, const float *input,
                                 const unsigned int length)
{
  output[0] = 0;
  for (unsigned int i = 1; i < length; ++i) {
    output[i] = input[i - 1] + output[i - 1];
  }
}

static int positive(const char* text){errno=0;char* end=nullptr;long n=strtol(text,&end,10);if(errno||end==text||*end||n<=0||n>INT_MAX)throw std::runtime_error("arguments must be positive source-range integers");return int(n);}
static int run(int argc, char *argv[])
{
  if (argc != 3) {
    std::cout << "Usage: " << argv[0] << " <repeat> <input length>\n";
    return 1;
  }
  int iterations = positive(argv[1]);
  int length = positive(argv[2]);
  // Original uint32 byte count and signed power-of-two rounding must not wrap.
  if(length>(1<<29))throw std::runtime_error("length exceeds safe source byte-count/rounding domain");

  if (iterations < 1) {
    std::cout << "Error, iterations cannot be 0 or negative. Exiting..\n";
    return -1;
  }
  if (!isPowerOf2(length)) {
    length = roundToPowerOf2(length);
  }

  std::vector<float> input(length);
  std::vector<float> output(length);
  std::vector<float> verificationOutput(length, 0.0f);

  fillRandom<float>(input.data(), length, 1, 0, 255);
  scanLargeArraysCPUReference(verificationOutput.data(), input.data(), length);

  std::cout << "Executing kernel for " << iterations << " iterations\n";
  std::cout << "-------------------------------------------\n";

  observe_begin(input.data(),verificationOutput.data(),length,iterations);
  work=Work{};
  thrust_scalar(output.data(), input.data(), length);
  observe_call(output.data(),0,0);

  observer_ns=0;
  auto start = std::chrono::steady_clock::now();
  for (int n = 0; n < iterations; n++) {
    thrust_scalar(output.data(), input.data(), length);
    observe_call(output.data(),1,n);
  }
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count()-observer_ns;
  std::cout << "Average execution time of Serial Thrust exclusive scan: "
            << time * 1e-3f / iterations << " (us)\n";

  bool first=compare<float>(output.data(), verificationOutput.data(), length, 0.001f);
  if (first) {
    std::cout << "PASS" << std::endl;
  } else {
    std::cout << "FAIL" << std::endl;
  }

  observer_ns=0;
  start = std::chrono::steady_clock::now();
  for (int n = 0; n < iterations; n++) {
    cub_scalar(output.data(), input.data(), length);
    observe_call(output.data(),2,n);
  }
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count()-observer_ns;
  std::cout << "Average execution time of Serial CUB exclusive scan: "
            << time * 1e-3f / iterations << " (us)\n";

  bool second=compare<float>(output.data(), verificationOutput.data(), length, 0.001f);
  if (second) {
    std::cout << "PASS" << std::endl;
  } else {
    std::cout << "FAIL" << std::endl;
  }

  observe_end(first,second);
  return first&&second ? 0:1;
}
int main(int argc,char** argv){try{return run(argc,argv);}catch(const std::exception& e){std::cerr<<"Scan3 error: "<<e.what()<<'\n';return 2;}}
