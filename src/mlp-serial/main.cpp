#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using scalar_t = float;

static inline std::size_t at(int row, int col, int ld)
{
  return static_cast<std::size_t>(row) + static_cast<std::size_t>(col) * ld;
}

static void forward(const std::vector<scalar_t>& input,
                    const std::vector<std::vector<scalar_t>>& weights,
                    const std::vector<std::vector<scalar_t>>& biases,
                    const std::vector<int>& features, int batch, int in_features,
                    bool use_relu, bool use_bias, std::vector<scalar_t>& output)
{
  std::vector<scalar_t> previous = input;
  int previous_features = in_features;
  for (std::size_t layer = 0; layer < weights.size(); ++layer) {
    const int out_features = features[layer];
    std::vector<scalar_t> current(static_cast<std::size_t>(out_features) * batch, 0.0f);
    for (int col = 0; col < batch; ++col) {
      for (int row = 0; row < out_features; ++row) {
        scalar_t sum = use_bias ? biases[layer][row] : 0.0f;
        for (int k = 0; k < previous_features; ++k)
          sum += weights[layer][at(k, row, previous_features)] * previous[at(k, col, previous_features)];
        if (use_relu && sum < 0.0f) sum = 0.0f;
        current[at(row, col, out_features)] = sum;
      }
    }
    previous.swap(current);
    previous_features = out_features;
  }
  output = std::move(previous);
}

static bool valid_args(int layers, int batch, int input_features, int hidden,
                       int outputs, int relu, int bias, int repeat)
{
  return layers > 0 && batch > 0 && input_features > 0 && hidden > 0 &&
         outputs > 0 && (relu == 0 || relu == 1) && (bias == 0 || bias == 1) && repeat > 0;
}

int main(int argc, char** argv)
{
  if (argc != 9) {
    std::fprintf(stderr, "Usage: %s <layers> <batch> <input_features> <hidden_dim> <outputs> <use_relu> <use_bias> <repeat>\n", argv[0]);
    return 1;
  }
  const int layers = std::atoi(argv[1]), batch = std::atoi(argv[2]);
  const int input_features = std::atoi(argv[3]), hidden = std::atoi(argv[4]);
  const int outputs = std::atoi(argv[5]), use_relu = std::atoi(argv[6]);
  const int use_bias = std::atoi(argv[7]), repeat = std::atoi(argv[8]);
  if (!valid_args(layers, batch, input_features, hidden, outputs, use_relu, use_bias, repeat)) {
    std::fprintf(stderr, "invalid arguments\n");
    return 1;
  }

  std::default_random_engine generator(123);
  std::uniform_real_distribution<scalar_t> distribution(-1.0f, 1.0f);
  std::vector<int> features(layers, hidden);
  features.back() = outputs;
  std::vector<scalar_t> input(static_cast<std::size_t>(batch) * input_features);
  for (auto& value : input) value = distribution(generator);

  std::vector<std::vector<scalar_t>> weights(layers), biases(layers);
  for (int layer = 0; layer < layers; ++layer) {
    const int in = layer == 0 ? input_features : features[layer - 1];
    weights[layer].resize(static_cast<std::size_t>(in) * features[layer]);
    for (auto& value : weights[layer]) value = distribution(generator);
  }
  for (int layer = 0; layer < layers; ++layer) {
    biases[layer].resize(features[layer]);
    for (auto& value : biases[layer]) value = distribution(generator);
  }

  std::vector<scalar_t> result;
  forward(input, weights, biases, features, batch, input_features, use_relu, use_bias, result);
  const std::vector<scalar_t> expected = result;
  bool ok = result.size() == static_cast<std::size_t>(batch) * outputs;
  for (scalar_t value : result) ok = ok && std::isfinite(value);
  std::printf("%s\n", ok ? "PASS" : "FAIL");

  const auto start = std::chrono::steady_clock::now();
  for (int r = 0; r < repeat; ++r)
    forward(input, weights, biases, features, batch, input_features, use_relu, use_bias, result);
  const auto end = std::chrono::steady_clock::now();
  double elapsed_us = std::chrono::duration<double, std::micro>(end - start).count();
  double max_error = 0.0;
  for (std::size_t i = 0; i < result.size(); ++i)
    max_error = std::max(max_error, static_cast<double>(std::fabs(result[i] - expected[i])));
  if (max_error > 1e-5) {
    std::printf("FAIL max_error=%g\n", max_error);
    return 1;
  }
  std::printf("Average execution time of MLP: %.3f (us)\n", elapsed_us / repeat);
  return ok ? 0 : 1;
}
