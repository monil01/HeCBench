#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>

namespace {

template <typename scalar_t, typename accscalar_t>
void sampleMultinomialOnce(int *dest, int distributions, int categories,
                           const scalar_t *sampled, const scalar_t *dist,
                           int stride_dist, int stride_categories) {
  const accscalar_t accZero = static_cast<accscalar_t>(0);
  const scalar_t zero = static_cast<scalar_t>(0);

  for (int curDist = 0; curDist < distributions; curDist++) {
    accscalar_t sum = accZero;
    for (int cat = 0; cat < categories; cat++) {
      const scalar_t val =
          dist[curDist * stride_dist + cat * stride_categories];
      sum += static_cast<accscalar_t>(val);
    }

    if (sum == accZero) {
      dest[curDist] = 0;
      continue;
    }

    const scalar_t sample = sampled[curDist];
    accscalar_t prevBucket = accZero;
    accscalar_t curBucket = accZero;
    bool found = false;

    for (int cat = 0; cat < categories; cat++) {
      const accscalar_t dist_val =
          static_cast<accscalar_t>(
              dist[curDist * stride_dist + cat * stride_categories]) /
          sum;
      prevBucket = curBucket;
      curBucket = prevBucket + dist_val;
      const bool inBucket =
          (sample < curBucket) && (sample >= prevBucket) && (dist_val > zero);

      if (inBucket) {
        dest[curDist] = cat;
        found = true;
        break;
      }
    }

    if (!found) {
      for (int cat = categories - 1; cat >= 0; --cat) {
        if (dist[curDist * stride_dist + cat * stride_categories] > zero) {
          dest[curDist] = cat;
          break;
        }
      }
    }
  }
}

}  // namespace

int main(int argc, char *argv[]) {
  if (argc != 4) {
    std::cerr << "Usage: " << argv[0]
              << " <number of distributions> <number of categories> <repeat>\n";
    return 1;
  }

  const int numDist = std::atoi(argv[1]);
  const int numCategories = std::atoi(argv[2]);
  const int repeat = std::atoi(argv[3]);

  if (numDist < 0 || numCategories < 0 || repeat <= 0) {
    std::cerr << "Invalid arguments\n";
    return 1;
  }

  std::vector<float> sample(numDist);
  std::default_random_engine g(123);
  std::uniform_real_distribution<float> uniform_distr(0.0f, 1.0f);
  for (int i = 0; i < numDist; i++) {
    sample[i] = uniform_distr(g);
  }

  std::vector<int> result(numDist);
  std::vector<int> result_ref(numDist);
  std::vector<float> distr(static_cast<size_t>(numDist) * numCategories);

  std::srand(123);
  for (int i = 0; i < numDist; i++) {
    for (int j = 0; j < numCategories; j++) {
      distr[static_cast<size_t>(i) * numCategories + j] =
          static_cast<float>(std::rand() % 100 + 1);
    }
  }

  sampleMultinomialOnce<float, float>(result.data(), numDist, numCategories,
                                      sample.data(), distr.data(),
                                      numCategories, 1);
  sampleMultinomialOnce<float, float>(result_ref.data(), numDist,
                                      numCategories, sample.data(),
                                      distr.data(), numCategories, 1);

  int error = 0;
  for (int i = 0; i < numDist; i++) {
    if (std::abs(result[i] - result_ref[i]) > 1) {
      std::cout << "results mismatch: " << i << " " << result[i] << " "
                << result_ref[i] << "\n";
      error = 1;
      break;
    }
  }
  std::cout << (error ? "FAIL" : "PASS") << "\n";

  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) {
    sampleMultinomialOnce<float, float>(result.data(), numDist, numCategories,
                                        sample.data(), distr.data(),
                                        numCategories, 1);
  }
  auto end = std::chrono::steady_clock::now();

  const auto time =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
          .count();
  std::cout << "Average execution time of sampleMultinomialOnce kernel: "
            << (time * 1e-3f) / repeat << " (us)\n";

  return error;
}
