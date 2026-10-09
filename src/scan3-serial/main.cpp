#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>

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

void exclusiveScan(float *output, const float *input, const unsigned int length)
{
  scanLargeArraysCPUReference(output, input, length);
}

int main(int argc, char *argv[])
{
  if (argc != 3) {
    std::cout << "Usage: " << argv[0] << " <repeat> <input length>\n";
    return 1;
  }
  int iterations = atoi(argv[1]);
  int length = atoi(argv[2]);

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

  exclusiveScan(output.data(), input.data(), length);

  auto start = std::chrono::steady_clock::now();
  for (int n = 0; n < iterations; n++) {
    exclusiveScan(output.data(), input.data(), length);
  }
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::cout << "Average execution time of Serial Thrust exclusive scan: "
            << time * 1e-3f / iterations << " (us)\n";

  if (compare<float>(output.data(), verificationOutput.data(), length, 0.001f)) {
    std::cout << "PASS" << std::endl;
  } else {
    std::cout << "FAIL" << std::endl;
  }

  start = std::chrono::steady_clock::now();
  for (int n = 0; n < iterations; n++) {
    exclusiveScan(output.data(), input.data(), length);
  }
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::cout << "Average execution time of Serial CUB exclusive scan: "
            << time * 1e-3f / iterations << " (us)\n";

  if (compare<float>(output.data(), verificationOutput.data(), length, 0.001f)) {
    std::cout << "PASS" << std::endl;
  } else {
    std::cout << "FAIL" << std::endl;
  }

  return 0;
}
