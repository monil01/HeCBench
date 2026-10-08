#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "reference.h"

static int parse_arg(char** argv, int argc, int index, int fallback) {
  if (index >= argc) return fallback;
  char* end = nullptr;
  long value = std::strtol(argv[index], &end, 10);
  if (end == argv[index] || *end != '\0' || value <= 0) return fallback;
  return static_cast<int>(value);
}

static void run_add_bias_qkv(int batch_size, int seq_len, int hidden_units,
                             int head_num, int repeat) {
  if (head_num <= 0 || hidden_units <= 0 || hidden_units % head_num != 0 ||
      hidden_units / head_num % 4 != 0) {
    std::fprintf(stderr,
                 "hidden_units must be divisible by head_num, and "
                 "size_per_head must be divisible by 4\n");
    std::exit(1);
  }

  const int valid_word_num = batch_size * seq_len;
  const int size_per_head = hidden_units / head_num;
  const int bias_size = 3 * hidden_units;
  const int total = valid_word_num * bias_size;
  const bool fnuz = false;

  std::vector<uint8_t> src(total);
  std::vector<uint16_t> bias(bias_size);
  std::vector<uint8_t> out(total);
  std::vector<uint8_t> ref_out(total);

  std::mt19937 rng(123);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  for (int i = 0; i < total; ++i) {
    src[i] = ref::f32_to_fp8_e4m3(dist(rng), fnuz);
  }
  for (int i = 0; i < bias_size; ++i) {
    bias[i] = ref::f32_to_bf16(dist(rng));
  }

  const float input_scale = 0.5f;
  const float output_scale = 1.25f;

  for (int i = 0; i < repeat; ++i) {
    addBiasQKV_reference(out.data(), src.data(), bias.data(), input_scale,
                         output_scale, valid_word_num, head_num,
                         size_per_head, hidden_units, fnuz);
  }

  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; ++i) {
    addBiasQKV_reference(out.data(), src.data(), bias.data(), input_scale,
                         output_scale, valid_word_num, head_num,
                         size_per_head, hidden_units, fnuz);
  }
  const auto end = std::chrono::steady_clock::now();
  const auto ns =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

  std::printf("Average execution time of the kernel: %f (us)\n",
              (ns * 1e-3) / repeat);

  addBiasQKV_reference(ref_out.data(), src.data(), bias.data(), input_scale,
                       output_scale, valid_word_num, head_num, size_per_head,
                       hidden_units, fnuz);

  int mismatches = 0;
  for (int i = 0; i < total; ++i) {
    if (out[i] != ref_out[i]) ++mismatches;
  }
  std::printf("%s\n", mismatches == 0 ? "PASS" : "FAIL");
}

int main(int argc, char** argv) {
  const int batch_size = parse_arg(argv, argc, 1, 2);
  const int seq_len = parse_arg(argv, argc, 2, 128);
  const int hidden_units = parse_arg(argv, argc, 3, 128);
  const int head_num = parse_arg(argv, argc, 4, 8);
  const int repeat = parse_arg(argv, argc, 5, 10);

  run_add_bias_qkv(batch_size, seq_len, hidden_units, head_num, repeat);
  return 0;
}
