#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

union type_caster_union {
  float f;
  uint32_t i;
};

static float binary_log(float input, int precision) {
  type_caster_union d1;
  d1.f = input;
  uint8_t exponent = (uint8_t)(((d1.i & 0x7F800000) >> 23) - 127);
  int m = 0;
  int sum_m = 0;
  float result = 0.0f;
  int test = (1 << exponent);
  float y = input / test;
  bool max_condition_met = false;
  uint64_t one = 1;
  uint64_t denom = 0;
  uint64_t prev_denom = 0;
  while ((sum_m < precision + 1 && y != 1.0f) || max_condition_met) {
    m = 0;
    while ((y < 2.0f) && (sum_m + m < precision + 1)) {
      y *= y;
      m++;
    }
    sum_m += m;
    prev_denom = denom;
    denom = one << sum_m;
    if (sum_m >= precision) break;
    if (prev_denom > denom) {
      max_condition_met = true;
      break;
    }
    result += 1.0f / (float)denom;
    y /= 2.0f;
  }
  return exponent + result;
}

static void log2_approx(std::vector<float>& inputs, std::vector<float>& outputs,
                        std::vector<int>& precision, int num_inputs,
                        int precision_count, int repeat) {
  for (int i = 0; i < precision_count; ++i) {
    auto start = std::chrono::high_resolution_clock::now();
    for (int k = 0; k < repeat; ++k) {
      int p = precision[i];
      for (int j = 0; j < num_inputs; ++j) {
        outputs[(size_t)i * num_inputs + j] = binary_log(inputs[j], p);
      }
    }
    auto end = std::chrono::high_resolution_clock::now();
    auto etime = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    std::cout << "\nIterative approximation with " << precision[i] << " bits of precision\n";
    std::cout << "Average kernel execution time " << etime * 1e-3 / repeat << " (us)\n";
  }
}

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cout << "Usage: ./main <config filename>\n";
    return 1;
  }

  std::ifstream message_file(argv[1]);
  if (!message_file) {
    std::cerr << "Unable to open config file: " << argv[1] << "\n";
    return 1;
  }
  std::string placeholder;
  long ceiling_val;
  int repeat;
  int precision_count;
  message_file >> placeholder >> ceiling_val;
  message_file >> placeholder >> repeat;
  message_file >> placeholder >> precision_count;
  std::vector<int> precision(precision_count, 0);
  message_file >> placeholder;
  for (int i = 0; i < precision_count; ++i) message_file >> precision[i];

  std::vector<float> inputs;
  for (long i = 1; i <= ceiling_val; i++) inputs.push_back((float)i);
  size_t inputs_size = inputs.size();
  std::cout << "Number of precision counts : " << precision_count << std::endl
            << " Number of inputs to evaluate for each precision: " << inputs_size << std::endl
            << " Number of runs for each precision : " << repeat << std::endl;

  std::vector<float> output_vals(inputs_size * precision_count);
  log2_approx(inputs, output_vals, precision, (int)inputs.size(), precision_count, repeat);

  std::vector<float> ref_vals(inputs_size, 0.0f);
  for (size_t i = 0; i < inputs_size; ++i) ref_vals[i] = std::log2(inputs[i]);

  bool pass = true;
  std::cout << "-------------- SUMMARY (Device results): --------------" << std::endl << std::endl;
  for (int i = 0; i < precision_count; ++i) {
    std::cout << "----- Iterative approximation with " << precision[i] << " bits of precision -----" << std::endl;
    float s = 0.0f;
    for (size_t j = 0; j < inputs_size; ++j) {
      float diff = output_vals[(size_t)i * inputs_size + j] - ref_vals[j];
      s += diff * diff;
    }
    s /= inputs.size();
    float rmse = std::sqrt(s);
    std::cout << "RMSE : " << rmse << std::endl;
    if (!std::isfinite(rmse)) pass = false;
  }
  std::cout << (pass ? "PASS" : "FAIL") << std::endl;
  return pass ? 0 : 1;
}
