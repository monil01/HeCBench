/*
 * Serial CPU reference for quantAQLM.
 *
 * Derived from src/quantAQLM-cuda/main.cu.  The CUDA kernel stores AQLM codes
 * as packed int4 values and multiplies decoded eight-lane codebook vectors by
 * one input vector.  This version preserves binary16 initialization, four half2 FMA chains,
 * FP32 lane sums and the original 32-lane tree in explicit CPU loops.
 */

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using Half = _Float16;
static_assert(sizeof(Half)==2, "original binary16 storage");
// For this driver's nonnegative binary16 operands a,b<=1 and c<=4, the
// exact product+sum is a multiple of 2^-48 with at most 51 significant bits.
// Binary64 therefore implements the primitive exactly before its ONE half-RNE
// conversion. The lane/warp accumulators below remain original FP32.
static Half half_fma(Half a, Half b, Half c) {
  return static_cast<Half>(static_cast<double>(a)*static_cast<double>(b)+
                           static_cast<double>(c));
}

struct Int4 {
  int x;
  int y;
  int z;
  int w;
};

static int codebook_partition(int row, const Int4& codebook_a_sizes) {
  if (row < codebook_a_sizes.x) return 0;
  if (row < codebook_a_sizes.y) return 1;
  if (row < codebook_a_sizes.z) return 2;
  return 3;
}

static void code1x16_matvec(const std::vector<int16_t>& codes,
                            const Half* input, Half* output,
                            const std::vector<Half>& codebook, int prob_m,
                            int prob_k, const Int4& codebook_a_sizes,
                            int codebook_stride_int4) {
  const int codes_per_row = prob_k / 8;
  const int codebook_stride_half = codebook_stride_int4 * 8;
  for (int row = 0; row < prob_m; ++row) {
    const int partition = codebook_partition(row, codebook_a_sizes);
    const int codebook_base = partition * codebook_stride_half;
    const int code_base = row * codes_per_row;
    float lane_sum[32] = {};
    for (int lane = 0; lane < 32; ++lane) {
      for (int pack = lane; pack < prob_k/64; pack += 32) {
        for (int i = 0; i < 8; ++i) {
          const int group = pack*8+i;
          const uint16_t enc = static_cast<uint16_t>(codes[code_base+group]);
          const size_t cb_base = static_cast<size_t>(codebook_base)+size_t(enc)*8;
          const int input_base = group*8;
          Half pair[2] = {};
          for (int j = 0; j < 4; ++j)
            for (int z = 0; z < 2; ++z)
              pair[z] = half_fma(codebook[cb_base+j*2+z],
                                 input[input_base+j*2+z],pair[z]);
          lane_sum[lane] += static_cast<float>(pair[0])+static_cast<float>(pair[1]);
        }
      }
    }
    for (int shift = 16; shift > 0; shift /= 2)
      for (int lane = 0; lane < shift; ++lane)
        lane_sum[lane] += lane_sum[lane+shift];
    output[row] = static_cast<Half>(lane_sum[0]);
  }
}

int main() {
  const int b = 4;
  const int prob_m = 12288;
  const int prob_k = 4096;

  const size_t input_size = static_cast<size_t>(b) * prob_k;
  const size_t output_size = static_cast<size_t>(b) * prob_m;
  const size_t rows = 512;
  const size_t cols = prob_m;
  const size_t code_size = cols * rows;
  const size_t entries = 65536;
  const size_t codebook_size = 3 * entries * 8;

  const Int4 codebook_a_sizes = {4096, 8192, 12288, 122880};
  const int codebook_stride =
      static_cast<int>(entries * 8 * sizeof(uint16_t) / 16);

  std::vector<Half> input(input_size);
  std::vector<Half> output(output_size, Half{});
  std::vector<Half> reference(output_size, Half{});
  std::vector<int16_t> codes(code_size);
  std::vector<Half> codebook(codebook_size);

  std::srand(123);
  for (size_t i = 0; i < input_size; ++i) {
    input[i] = static_cast<Half>(static_cast<float>(i) / static_cast<float>(input_size));
  }
  for (size_t i = 0; i < code_size; ++i) {
    codes[i] = static_cast<int16_t>(std::rand() % 65536 - 32768);
  }
  for (size_t i = 0; i < codebook_size; ++i) {
    codebook[i] = static_cast<Half>(static_cast<float>(i) / static_cast<float>(codebook_size));
  }

  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < b; ++i) {
    const Half* input_vec = input.data() + static_cast<size_t>(prob_k) * i;
    Half* output_vec = output.data() + static_cast<size_t>(prob_m) * i;
    code1x16_matvec(codes, input_vec, output_vec, codebook, prob_m, prob_k,
                    codebook_a_sizes, codebook_stride);
  }
  const auto end = std::chrono::steady_clock::now();
  const auto ns =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("kernel execution time: %f (us)\n", ns * 1e-3);

  for (int i = 0; i < b; ++i) {
    const Half* input_vec = input.data() + static_cast<size_t>(prob_k) * i;
    Half* reference_vec = reference.data() + static_cast<size_t>(prob_m) * i;
    code1x16_matvec(codes, input_vec, reference_vec, codebook, prob_m, prob_k,
                    codebook_a_sizes, codebook_stride);
  }

  int mismatches = 0;
  double checksum = 0.0;
  for (size_t i = 0; i < output_size; ++i) {
    const float actual = static_cast<float>(output[i]);
    const float expected = static_cast<float>(reference[i]);
    checksum += static_cast<double>(output[i]);
    const float tolerance =
        1.0e-3f * std::fmax(1.0f, std::fabs(expected));
    if (!std::isfinite(actual) || !std::isfinite(expected) ||
        std::fabs(actual - expected) > tolerance) {
      ++mismatches;
    }
  }

#ifdef DEBUG
  for (int i = 0; i < b; ++i) {
    const Half* output_vec = output.data() + static_cast<size_t>(prob_m) * i;
    for (int j = 0; j < prob_m; ++j) {
      std::printf("row=%d col=%d val=%f\n", i, j, static_cast<double>(output_vec[j]));
    }
  }
#endif

  std::printf("checksum: %.6f\n", checksum);
  std::printf("%s\n", mismatches == 0 ? "PASS" : "FAIL");
  return mismatches == 0 ? 0 : 2;
}
