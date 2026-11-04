#include <chrono>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>

using metric_type = int;
using store_value_type = float;
using ullint = unsigned long long int;

struct storeElement {
  int32_t tag;
  metric_type metric;
  ullint time;
  store_value_type value;
};

struct kurtosisResult {
  int count;
  float mean;
  float m2;
  float m3;
  float m4;

  kurtosisResult() : count(0), mean(0), m2(0), m3(0), m4(0) {}
  kurtosisResult(int count_, float mean_, float m2_, float m3_, float m4_)
      : count(count_), mean(mean_), m2(m2_), m3(m3_), m4(m4_) {}
};

struct compensatedSum {
  float sum = 0.0f;
  float correction = 0.0f;

  void add(float value) {
    const float adjusted = value - correction;
    const float next = sum + adjusted;
    correction = (next - sum) - adjusted;
    sum = next;
  }
};

static kurtosisResult reduce_kurtosis(const std::vector<storeElement> &elements) {
  kurtosisResult result;
  if (elements.empty()) return result;

  // M2, M3 and M4 are unnormalized central power sums. Center before
  // summation to retain small differences on a large common offset.
  const float anchor = elements.front().value;
  compensatedSum shifted_sum;
  for (const storeElement &element : elements) {
    shifted_sum.add(element.value - anchor);
  }
  const float shifted_mean = shifted_sum.sum / static_cast<float>(elements.size());
  result.count = static_cast<int>(elements.size());
  result.mean = anchor + shifted_mean;

  compensatedSum m2, m3, m4;
  for (const storeElement &element : elements) {
    const float delta = (element.value - anchor) - shifted_mean;
    const float delta2 = delta * delta;
    m2.add(delta2);
    m3.add(delta2 * delta);
    m4.add(delta2 * delta2);
  }
  result.m2 = m2.sum;
  result.m3 = m3.sum;
  result.m4 = m4.sum;
  return result;
}

static size_t kurtosis(const std::vector<storeElement> &elements, int repeat,
                       kurtosisResult **result) {
  kurtosisResult scratch;
  // Keep every requested reduction observable, including discarded repeats.
  volatile float completed_moment = 0.0f;
  for (int i = 0; i < repeat - 1; ++i) {
    scratch = reduce_kurtosis(elements);
    completed_moment = scratch.mean;
    completed_moment = scratch.m2;
    completed_moment = scratch.m3;
    completed_moment = scratch.m4;
  }
  (void)completed_moment;

  *result = new kurtosisResult(reduce_kurtosis(elements));
  return sizeof(kurtosisResult);
}

int main(int argc, char *argv[]) {
  if (argc != 3) {
    std::cout << "Usage ./main <elemCount> <repeat>\n";
    return 1;
  }

  const int elemCount = std::atoi(argv[1]);
  const int repeat = std::atoi(argv[2]);

  std::vector<storeElement> elem(static_cast<size_t>(elemCount));

  std::mt19937 gen(19937);
  std::uniform_real_distribution<float> dis(1.0f, 2.0f);
  for (int i = 0; i < elemCount; i++) {
    elem[static_cast<size_t>(i)] = {i, 0, static_cast<ullint>(i), dis(gen)};
  }

  auto start = std::chrono::steady_clock::now();

  kurtosisResult *result = nullptr;
  const size_t s = kurtosis(elem, repeat, &result);

  auto end = std::chrono::steady_clock::now();
  auto time =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::cout << "Total serial compute time: " << time * 1e-9 << " (s)\n";

  std::cout << "Results:" << std::endl;
  std::cout << s << " " << result->count << " " << result->m2 << " "
            << result->m3 << " " << result->m4 << std::endl;

  delete result;
  return 0;
}
