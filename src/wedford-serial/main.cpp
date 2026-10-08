#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

static void welford_serial(const float *input, float *out_mean, float *out_var,
                           int bs, int fs, int ss)
{
  for (int fid = 0; fid < fs; fid++) {
    float mean = 0.0f;
    float m2 = 0.0f;
    int count = 0;
    for (int bid = 0; bid < bs; bid++) {
      for (int s = 0; s < ss; s++) {
        float x = input[(size_t)bid * ss * fs + (size_t)fid * ss + s];
        count++;
        float d = x - mean;
        mean += d / count;
        m2 += d * (x - mean);
      }
    }
    out_mean[fid] = mean;
    out_var[fid] = m2 / count;
  }
}

static void welford_reference(const float *input, float *out_mean, float *out_var,
                              int bs, int fs, int ss)
{
  for (int fid = 0; fid < fs; fid++) {
    float sum = 0.0f;
    float sum2 = 0.0f;
    for (int bid = 0; bid < bs; bid++) {
      for (int s = 0; s < ss; s++) {
        float x = input[(size_t)bid * ss * fs + (size_t)fid * ss + s];
        sum += x;
        sum2 += x * x;
      }
    }
    float n = (float)(bs * ss);
    float mean = sum / n;
    out_mean[fid] = mean;
    out_var[fid] = sum2 / n - mean * mean;
  }
}

int main(int argc, char **argv)
{
  if (argc != 5) {
    std::printf("Usage: %s <batch_size> <spatial_size> <feature_size> <repeat>\n", argv[0]);
    return 1;
  }
  int batch_size = std::atoi(argv[1]);
  int spatial_size = std::atoi(argv[2]);
  int feature_size = std::atoi(argv[3]);
  int repeat = std::atoi(argv[4]);
  if (batch_size <= 0 || spatial_size <= 0 || feature_size <= 0 || repeat <= 0) return 1;

  size_t input_size = (size_t)batch_size * spatial_size * feature_size;
  float *input = (float *)std::malloc(input_size * sizeof(float));
  float *mean = (float *)std::malloc((size_t)feature_size * sizeof(float));
  float *var = (float *)std::malloc((size_t)feature_size * sizeof(float));
  float *r_mean = (float *)std::malloc((size_t)feature_size * sizeof(float));
  float *r_var = (float *)std::malloc((size_t)feature_size * sizeof(float));
  if (!input || !mean || !var || !r_mean || !r_var) return 1;

  std::srand(123);
  for (size_t i = 0; i < input_size; i++) input[i] = std::rand() / (float)RAND_MAX;

  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++)
    welford_serial(input, mean, var, batch_size, feature_size, spatial_size);
  auto end = std::chrono::steady_clock::now();
  long ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average kernel execution time %f (ms)\n", ns * 1e-6f / repeat);

  welford_reference(input, r_mean, r_var, batch_size, feature_size, spatial_size);
  bool ok = true;
  for (int i = 0; i < feature_size; i++) {
    if (std::fabs(var[i] - r_var[i]) > 1e-3f || std::fabs(mean[i] - r_mean[i]) > 1e-3f) {
      std::printf("Error at index %d: %f %f %f %f\n", i, var[i], r_var[i], mean[i], r_mean[i]);
      ok = false;
      break;
    }
  }
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  std::free(input); std::free(mean); std::free(var); std::free(r_mean); std::free(r_var);
  return ok ? 0 : 1;
}
