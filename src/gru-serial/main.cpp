#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

class Half {
 public:
  Half() : bits_(0) {}
  Half(float value) : bits_(float_to_half_bits(value)) {}

  operator float() const { return half_bits_to_float(bits_); }

 private:
  uint16_t bits_;

  static uint16_t float_to_half_bits(float value) {
    union {
      float f;
      uint32_t u;
    } in = {value};

    const uint32_t sign = (in.u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((in.u >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = in.u & 0x7fffffu;

    if (exp <= 0) {
      if (exp < -10) {
        return (uint16_t)sign;
      }
      mant |= 0x800000u;
      const uint32_t shift = (uint32_t)(14 - exp);
      uint32_t half_mant = mant >> shift;
      const uint32_t round_bit = (mant >> (shift - 1)) & 1u;
      const uint32_t sticky = mant & ((1u << (shift - 1)) - 1u);
      if (round_bit && (sticky || (half_mant & 1u))) {
        ++half_mant;
      }
      return (uint16_t)(sign | half_mant);
    }

    if (exp >= 31) {
      if (((in.u >> 23) & 0xffu) == 0xffu && mant != 0) {
        return (uint16_t)(sign | 0x7c00u | (mant >> 13) | 1u);
      }
      return (uint16_t)(sign | 0x7c00u);
    }

    uint32_t half = sign | ((uint32_t)exp << 10) | (mant >> 13);
    const uint32_t round = mant & 0x1fffu;
    if (round > 0x1000u || (round == 0x1000u && (half & 1u))) {
      ++half;
    }
    return (uint16_t)half;
  }

  static float half_bits_to_float(uint16_t bits) {
    const uint32_t sign = (uint32_t)(bits & 0x8000u) << 16;
    uint32_t exp = (bits >> 10) & 0x1fu;
    uint32_t mant = bits & 0x03ffu;
    uint32_t out;

    if (exp == 0) {
      if (mant == 0) {
        out = sign;
      } else {
        exp = 1;
        while ((mant & 0x0400u) == 0) {
          mant <<= 1;
          --exp;
        }
        mant &= 0x03ffu;
        out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
      }
    } else if (exp == 31) {
      out = sign | 0x7f800000u | (mant << 13);
    } else {
      out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }

    union {
      uint32_t u;
      float f;
    } result = {out};
    return result.f;
  }
};

static inline float sigmoid(float value) {
  return 1.0f / (1.0f + std::exp(-value));
}

template <typename scalar_t, typename accscalar_t, typename index_type>
void gru_cell_forward(const scalar_t* input,
                      const scalar_t* hidden,
                      const scalar_t* bias1,
                      const scalar_t* bias2,
                      const scalar_t* hx,
                      scalar_t* hy,
                      scalar_t* storage,
                      index_type hsz,
                      index_type total_elements) {
  for (index_type linear_idx = 0; linear_idx < total_elements; ++linear_idx) {
    const index_type batch_idx = linear_idx / hsz;
    const index_type hidden_idx = linear_idx % hsz;
    index_type offset = batch_idx * 3 * hsz + hidden_idx;

    const scalar_t ir = input[offset + 0 * hsz];
    const scalar_t ii = input[offset + 1 * hsz];
    const scalar_t in = input[offset + 2 * hsz];
    const scalar_t hr = hidden[offset + 0 * hsz];
    const scalar_t hi = hidden[offset + 1 * hsz];
    const scalar_t hn = hidden[offset + 2 * hsz];
    const scalar_t hx_value = hx[linear_idx];

    const scalar_t b1r = bias1[hidden_idx + 0 * hsz];
    const scalar_t b1i = bias1[hidden_idx + 1 * hsz];
    const scalar_t b1n = bias1[hidden_idx + 2 * hsz];
    const scalar_t b2r = bias2[hidden_idx + 0 * hsz];
    const scalar_t b2i = bias2[hidden_idx + 1 * hsz];
    const scalar_t b2n = bias2[hidden_idx + 2 * hsz];

    const accscalar_t rg =
        sigmoid((accscalar_t)ir + (accscalar_t)hr + (accscalar_t)b1r +
                (accscalar_t)b2r);
    const accscalar_t ig =
        sigmoid((accscalar_t)ii + (accscalar_t)hi + (accscalar_t)b1i +
                (accscalar_t)b2i);
    const accscalar_t ng =
        std::tanh((accscalar_t)in + (accscalar_t)b1n +
                  rg * ((accscalar_t)hn + (accscalar_t)b2n));

    hy[linear_idx] =
        (scalar_t)(ng + ig * ((accscalar_t)hx_value - ng));

    offset = batch_idx * 5 * hsz + hidden_idx;
    storage[offset + 0 * hsz] = (scalar_t)rg;
    storage[offset + 1 * hsz] = (scalar_t)ig;
    storage[offset + 2 * hsz] = (scalar_t)ng;
    storage[offset + 3 * hsz] = hx_value;
    storage[offset + 4 * hsz] = (scalar_t)((accscalar_t)hn + (accscalar_t)b2n);
  }
}

template <typename scalar_t, typename accscalar_t, typename index_type>
void reference(const scalar_t* input,
               const scalar_t* hidden,
               const scalar_t* bias1,
               const scalar_t* bias2,
               const scalar_t* hx,
               scalar_t* hy,
               scalar_t* storage,
               index_type hsz,
               index_type total_elements) {
  for (index_type linear_idx = 0; linear_idx < total_elements; ++linear_idx) {
    const index_type batch_idx = linear_idx / hsz;
    const index_type hidden_idx = linear_idx % hsz;
    const index_type inp_offset = batch_idx * 3 * hsz + hidden_idx;

    const scalar_t ir = input[inp_offset + 0 * hsz];
    const scalar_t ii = input[inp_offset + 1 * hsz];
    const scalar_t in = input[inp_offset + 2 * hsz];
    const scalar_t hr = hidden[inp_offset + 0 * hsz];
    const scalar_t hi = hidden[inp_offset + 1 * hsz];
    const scalar_t hn = hidden[inp_offset + 2 * hsz];
    const scalar_t hx_value = hx[linear_idx];

    const scalar_t b1r = bias1[hidden_idx + 0 * hsz];
    const scalar_t b1i = bias1[hidden_idx + 1 * hsz];
    const scalar_t b1n = bias1[hidden_idx + 2 * hsz];
    const scalar_t b2r = bias2[hidden_idx + 0 * hsz];
    const scalar_t b2i = bias2[hidden_idx + 1 * hsz];
    const scalar_t b2n = bias2[hidden_idx + 2 * hsz];

    const accscalar_t rg =
        sigmoid((accscalar_t)ir + (accscalar_t)hr + (accscalar_t)b1r +
                (accscalar_t)b2r);
    const accscalar_t ig =
        sigmoid((accscalar_t)ii + (accscalar_t)hi + (accscalar_t)b1i +
                (accscalar_t)b2i);
    const accscalar_t ng =
        std::tanh((accscalar_t)in + (accscalar_t)b1n +
                  rg * ((accscalar_t)hn + (accscalar_t)b2n));

    hy[linear_idx] =
        (scalar_t)(ng + ig * ((accscalar_t)hx_value - ng));

    const index_type stor_offset = batch_idx * 5 * hsz + hidden_idx;
    storage[stor_offset + 0 * hsz] = (scalar_t)rg;
    storage[stor_offset + 1 * hsz] = (scalar_t)ig;
    storage[stor_offset + 2 * hsz] = (scalar_t)ng;
    storage[stor_offset + 3 * hsz] = hx_value;
    storage[stor_offset + 4 * hsz] =
        (scalar_t)((accscalar_t)hn + (accscalar_t)b2n);
  }
}

int main(int argc, char** argv) {
  if (argc != 4) {
    std::printf("Usage: %s <number of sequences> <hidden size> <repeat>\n",
                argv[0]);
    return 1;
  }

  const int vsz = std::atoi(argv[1]);
  const int hsz = std::atoi(argv[2]);
  const int repeat = std::atoi(argv[3]);
  if (vsz <= 0 || hsz <= 0 || repeat <= 0) {
    std::fprintf(stderr, "All arguments must be positive integers.\n");
    return 1;
  }

  const size_t total_elements = (size_t)vsz * (size_t)hsz;
  if (total_elements > (size_t)std::numeric_limits<int>::max()) {
    std::fprintf(stderr, "Problem size exceeds int-indexed CUDA reference.\n");
    return 1;
  }

  const size_t input_size = 3 * total_elements;
  const size_t hidden_size = 3 * total_elements;
  const size_t bias_size = 3 * (size_t)hsz;
  const size_t store_size = 5 * total_elements;
  const size_t state_size = total_elements;

  std::vector<Half> h_input(input_size);
  std::vector<Half> h_hidden(hidden_size);
  std::vector<Half> h_input_bias(bias_size);
  std::vector<Half> h_hidden_bias(bias_size);
  std::vector<Half> h_hx(state_size);
  std::vector<Half> h_hy(state_size);
  std::vector<Half> h_store(store_size);
  std::vector<Half> h_hy_ref(state_size);
  std::vector<Half> h_store_ref(store_size);

  std::default_random_engine gen(123);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

  for (Half& value : h_input) value = dist(gen);
  for (Half& value : h_hidden) value = dist(gen);
  for (size_t i = 0; i < bias_size; ++i) {
    h_input_bias[i] = dist(gen);
    h_hidden_bias[i] = dist(gen);
  }
  for (Half& value : h_hx) value = dist(gen);

  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; ++i) {
    gru_cell_forward<Half, float, int>(
        h_input.data(), h_hidden.data(), h_input_bias.data(),
        h_hidden_bias.data(), h_hx.data(), h_hy.data(), h_store.data(), hsz,
        (int)total_elements);
  }
  const auto end = std::chrono::steady_clock::now();
  const auto elapsed_ns =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

  std::printf("Average execution time of gru_cell_forward: %f (us)\n",
              (elapsed_ns * 1e-3f) / repeat);

  reference<Half, float, int>(
      h_input.data(), h_hidden.data(), h_input_bias.data(),
      h_hidden_bias.data(), h_hx.data(), h_hy_ref.data(), h_store_ref.data(),
      hsz, (int)total_elements);

  bool ok = true;
  for (size_t i = 0; i < state_size; ++i) {
    if (std::fabs((float)h_hy[i] - (float)h_hy_ref[i]) > 1e-3f) {
      ok = false;
      break;
    }
  }
  for (size_t i = 0; i < store_size; ++i) {
    if (std::fabs((float)h_store[i] - (float)h_store_ref[i]) > 1e-3f) {
      ok = false;
      break;
    }
  }
  std::printf("%s\n", ok ? "PASS" : "FAIL");

  return ok ? 0 : 1;
}
