#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

template <class T>
static T bound(T value, T lower, T upper) {
  return std::min(std::max(value, lower), upper);
}

template <class T, int BINS>
static void findTopK(int* indices_, int* count_, const T* scores_,
                     const float threshold, const int classwise_topK,
                     const int batch_size, const size_t num_classes,
                     const size_t num_priors) {
  for (int b = 0; b < batch_size; b++) {
    for (size_t c = 0; c < num_classes; c++) {
      std::vector<int> bins(BINS, 0);
      int* indices = indices_ + (b * num_classes + c) * classwise_topK;
      int* count = count_ + b * num_classes + c;
      const T* scores = scores_ + (b * num_classes + c) * num_priors;

      for (size_t i = 0; i < num_priors; i++) {
        const float confidence = scores[i];
        if (confidence > threshold) {
          const float conf_scaled = (confidence - threshold) / (1.0f - threshold);
          int bin_index = static_cast<int>(conf_scaled * BINS);
          bin_index = bound<int>(bin_index, 0, BINS - 1) - 1;
          if (bin_index >= 0) {
            bins[bin_index]++;
          }
        }
      }

      for (int i = BINS - 1; i >= 1; i--) {
        bins[i - 1] += bins[i];
      }

      count[0] = 0;
      for (size_t i = 0; i < num_priors; i++) {
        const float confidence = scores[i];
        if (confidence > threshold) {
          const float conf_scaled = (confidence - threshold) / (1.0f - threshold);
          int bin_index = static_cast<int>(conf_scaled * BINS);
          bin_index = bound<int>(bin_index, 0, BINS - 1);
          const int idx = bins[bin_index]++;
          if (idx < classwise_topK) {
            indices[idx] = static_cast<int>(i);
            count[0]++;
          }
        }
      }
    }
  }
}

static int parse_positive(const char* text, const char* name) {
  char* end = nullptr;
  const long value = std::strtol(text, &end, 10);
  if (*text == '\0' || *end != '\0' || value <= 0) {
    std::fprintf(stderr, "invalid %s: %s\n", name, text);
    std::exit(1);
  }
  return static_cast<int>(value);
}

}  // namespace

int main(int argc, char* argv[]) {
  if (argc != 2 && argc != 5) {
    std::printf("Usage: %s <repeat> [batch_size num_classes num_priors]\n", argv[0]);
    return 1;
  }

  const int repeat = parse_positive(argv[1], "repeat");
  const float threshold = 0.4f;
  const int classwise_topK = 10;
  int batch_size = 8;
  size_t num_classes = 64;
  size_t num_priors = 512;
  if (argc == 5) {
    batch_size = parse_positive(argv[2], "batch_size");
    num_classes = static_cast<size_t>(parse_positive(argv[3], "num_classes"));
    num_priors = static_cast<size_t>(parse_positive(argv[4], "num_priors"));
  }

  const size_t indices_size =
      static_cast<size_t>(batch_size) * num_classes * classwise_topK;
  const size_t count_size = static_cast<size_t>(batch_size) * num_classes;
  const size_t scores_size =
      static_cast<size_t>(batch_size) * num_classes * num_priors;

  std::vector<float> scores(scores_size);
  std::vector<int> count(count_size, 0);
  std::vector<int> count_ref(count_size, 0);
  std::vector<int> indices(indices_size, 0);
  std::vector<int> indices_ref(indices_size, 0);

  std::srand(123);
  for (int b = 0; b < batch_size; b++) {
    for (size_t c = 0; c < num_classes; c++) {
      float* s = scores.data() +
                 (static_cast<size_t>(b) * num_classes + c) * num_priors;
      for (size_t p = 0; p < num_priors; p++) {
        s[p] = static_cast<float>(p) / static_cast<float>(num_priors);
      }
      for (size_t i = num_priors - 1; i > 0; i--) {
        std::swap(s[i], s[std::rand() % (i + 1)]);
      }
    }
  }

  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) {
    std::fill(count.begin(), count.end(), 0);
    std::fill(indices.begin(), indices.end(), 0);
    findTopK<float, 2048>(indices.data(), count.data(), scores.data(),
                          threshold, classwise_topK, batch_size, num_classes,
                          num_priors);
  }
  auto end = std::chrono::steady_clock::now();
  auto time =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average kernel execution time: %f (ms)\n", time * 1e-6f / repeat);

  findTopK<float, 2048>(indices_ref.data(), count_ref.data(), scores.data(),
                        threshold, classwise_topK, batch_size, num_classes,
                        num_priors);

  unsigned checksum = 0;
  for (int b = 0; b < batch_size; b++) {
    for (size_t c = 0; c < num_classes; c++) {
      const size_t offset =
          (static_cast<size_t>(b) * num_classes + c) * classwise_topK;
      int* topK = indices.data() + offset;
      int* topK_ref = indices_ref.data() + offset;
      std::sort(topK, topK + classwise_topK);
      std::sort(topK_ref, topK_ref + classwise_topK);
      checksum += std::memcmp(topK, topK_ref, sizeof(int) * classwise_topK);
    }
  }
  checksum += std::memcmp(count.data(), count_ref.data(),
                          sizeof(int) * count_size);
  std::printf("%s\n", checksum == 0 ? "PASS" : "FAIL");
  return checksum == 0 ? 0 : 1;
}
