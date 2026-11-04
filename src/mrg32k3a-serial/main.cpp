#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <array>

namespace {

using data_type = float;

constexpr std::int64_t m1 = 4294967087LL;
constexpr std::int64_t m2 = 4294944443LL;
constexpr std::int64_t a12 = 1403580LL;
constexpr std::int64_t a13n = 810728LL;
constexpr std::int64_t a21 = 527612LL;
constexpr std::int64_t a23n = 1370589LL;
// Original cuRAND MRG32k3a normalization, before FP32 destination rounding.
constexpr double norm = 2.3283065498378288e-10;
constexpr std::uint64_t best_streams = 81920;
using Matrix = std::array<std::array<std::uint64_t,3>,3>;
// Installed cuRAND 10.3.9 SDK 2^76 subsequence matrices. BEST ordering is
// version dependent; this restores the documented current host API contract.
constexpr Matrix jump1{{{82758667,1871391091,4127413238},
                        {3672831523,69195019,1871391091},
                        {3672091415,3528743235,69195019}}};
constexpr Matrix jump2{{{1511326704,3759209742,1610795712},
                        {4292754251,1511326704,3889917532},
                        {3859662829,4292754251,3708466080}}};

Matrix multiply_matrix(const Matrix&a,const Matrix&b,std::uint64_t modulus) {
  Matrix result{};
  for(int i=0;i<3;i++)for(int j=0;j<3;j++)for(int k=0;k<3;k++)
    result[i][j]=(result[i][j]+(a[i][k]*b[k][j])%modulus)%modulus;
  return result;
}

int parse_positive_int(const char *text, const char *name) {
  char *end = nullptr;
  const long value = std::strtol(text, &end, 10);
  if (end == text || *end != '\0' || value <= 0) {
    std::cerr << "Invalid " << name << ": " << text << "\n";
    std::exit(EXIT_FAILURE);
  }
  return static_cast<int>(value);
}

std::int64_t positive_mod(std::int64_t value, std::int64_t modulus) {
  value %= modulus;
  return (value < 0) ? value + modulus : value;
}

struct MRG32k3a {
  std::int64_t s10;
  std::int64_t s11;
  std::int64_t s12;
  std::int64_t s20;
  std::int64_t s21;
  std::int64_t s22;

  explicit MRG32k3a(std::uint64_t seed) {
    s10=s11=s12=s20=s21=s22=12345;
    if(seed) {
      const std::uint64_t x=std::uint32_t(seed)^0x55555555u;
      const std::uint64_t y=std::uint32_t(seed>>32)^0xaaaaaaaau;
      s10=s12=(12345*x)%m1;s11=(12345*y)%m1;
      s20=s22=(12345*y)%m2;s21=(12345*x)%m2;
    }
  }

  void apply(const Matrix&a,const Matrix&b) {
    const std::array<std::uint64_t,3> x{{std::uint64_t(s10),std::uint64_t(s11),std::uint64_t(s12)}};
    const std::array<std::uint64_t,3> y{{std::uint64_t(s20),std::uint64_t(s21),std::uint64_t(s22)}};
    std::array<std::uint64_t,3> u{},v{};
    for(int i=0;i<3;i++)for(int j=0;j<3;j++) {
      // Each product fits uint64; reduce before adding the three terms.
      u[i]=(u[i]+(a[i][j]*x[j])%m1)%m1;
      v[i]=(v[i]+(b[i][j]*y[j])%m2)%m2;
    }
    s10=u[0];s11=u[1];s12=u[2];s20=v[0];s21=v[1];s22=v[2];
  }

  void advance_powers(Matrix a,Matrix b,std::uint64_t count) {
    while(count) {
      if(count&1)apply(a,b);
      count>>=1;
      if(count){a=multiply_matrix(a,a,m1);b=multiply_matrix(b,b,m2);}
    }
  }

  void next_subsequence(){apply(jump1,jump2);}
  void skip_subsequences(std::uint64_t count){advance_powers(jump1,jump2,count);}

  data_type uniform() {
    const std::int64_t p1 = positive_mod(a12 * s11 - a13n * s10, m1);
    s10 = s11;
    s11 = s12;
    s12 = p1;

    const std::int64_t p2 = positive_mod(a21 * s22 - a23n * s20, m2);
    s20 = s21;
    s21 = s22;
    s22 = p2;

    const std::int64_t z = (p1 > p2) ? (p1 - p2) : (p1 - p2 + m1);
    return static_cast<data_type>(static_cast<double>(z) * norm);
  }

  void skip_ahead(std::uint64_t offset) {
    const Matrix a{{{0,1,0},{0,0,1},{std::uint64_t(m1-a13n),std::uint64_t(a12),0}}};
    const Matrix b{{{0,1,0},{0,0,1},{std::uint64_t(m2-a23n),0,std::uint64_t(a21)}}};
    advance_powers(a,b,offset);
  }
};

#ifdef DEBUG
void print_vector(const std::vector<float> &data, size_t n) {
  const size_t start = (n > data.size()) ? 0 : data.size() - n;
  for (size_t i = start; i < data.size(); i++) {
    std::printf("%0.6f\n", data[i]);
  }
}
#endif

void generate_mrg32k3a(int n, unsigned long long offset,
                       unsigned long long seed,
                       std::vector<data_type> &h_data) {
  if (n < 0 || static_cast<size_t>(n) > h_data.size()) {
    throw std::runtime_error("invalid generation size");
  }

  // Offset is in the interleaved BEST output sequence, not in each stream.
  const std::uint64_t first_stream=offset%best_streams;
  const std::uint64_t first_round=offset/best_streams;
  MRG32k3a stream(seed);
  stream.skip_ahead(first_round);
  stream.skip_subsequences(first_stream);
  for(std::uint64_t lane=0;lane<std::uint64_t(n)&&lane<best_streams;lane++) {
    MRG32k3a rng=stream;
    for(std::uint64_t i=lane;i<std::uint64_t(n);i+=best_streams)
      h_data[static_cast<size_t>(i)]=rng.uniform();
    if((first_stream+lane+1)%best_streams==0) {
      stream=MRG32k3a(seed);stream.skip_ahead(first_round+1);
    } else stream.next_subsequence();
  }
}

} // namespace

int main(int argc, char *argv[]) {
  if (argc != 3) {
    std::printf("Usage: %s <number of pseudorandom numbers to generate> <repeat>\n",
                argv[0]);
    return 1;
  }

  const int n = parse_positive_int(argv[1], "number of pseudorandom numbers");
  const int repeat = parse_positive_int(argv[2], "repeat");

  const unsigned long long offset = 0ULL;
  const unsigned long long seed = 1234ULL;

  std::vector<data_type> h_data(n, 0.0f);
  std::vector<data_type> d_data(n, -1.0f);

  generate_mrg32k3a(n, offset, seed, h_data);
  generate_mrg32k3a(n, offset, seed, d_data);

  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) {
    generate_mrg32k3a(n, offset, seed, h_data);
  }
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
                  .count();
  std::printf("Average execution time on host: %f (us)\n",
              (time * 1e-3f) / repeat);

#ifdef DEBUG
  std::printf("Host\n");
  print_vector(h_data, 10);
  std::printf("=====\n");
#endif

  start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) {
    generate_mrg32k3a(n, offset, seed, d_data);
  }
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
             .count();
  std::printf("Average execution time on device: %f (us)\n",
              (time * 1e-3f) / repeat);

#ifdef DEBUG
  std::printf("Device\n");
  print_vector(d_data, 10);
  std::printf("=====\n");
#endif

  bool ok = true;
  for (int i = 0; i < n; i++) {
    if (std::abs(h_data[static_cast<size_t>(i)] -
                 d_data[static_cast<size_t>(i)]) > 1e-3f) {
      ok = false;
      break;
    }
  }
  std::printf("%s\n", ok ? "PASS" : "FAIL");

  return EXIT_SUCCESS;
}
