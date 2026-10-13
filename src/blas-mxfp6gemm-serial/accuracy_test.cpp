#define main benchmark_entry
#include "main.cpp"
#undef main

// Independent OCP E2M3 value table, not the production exponent decoder.
static const double positive[32] = {
  0.,.125,.25,.375,.5,.625,.75,.875,
  1.,1.125,1.25,1.375,1.5,1.625,1.75,1.875,
  2.,2.25,2.5,2.75,3.,3.25,3.5,3.75,
  4.,4.5,5.,5.5,6.,6.5,7.,7.5
};
static double oracle_element(const std::vector<uint8_t>& bytes,
                             const std::vector<uint8_t>& scales,
                             int row, int column, int k)
{
  const size_t offset = size_t(row)*(k*3/4)+(column/4)*3;
  const uint32_t word = bytes[offset] | uint32_t(bytes[offset+1])<<8 |
                        uint32_t(bytes[offset+2])<<16;
  const unsigned code = (word >> ((column%4)*6))&63;
  const double value = code&32 ? -positive[code&31] : positive[code];
  return value * std::pow(2., int(scales[size_t(row)*(k/32)+column/32])-127);
}
// Numeric nearest/even BF16 rounding, independent of production bit rounding.
static double oracle_bf16(float value)
{
  if (value == 0.f) return value;
  int exponent;
  const double magnitude = std::frexp(std::fabs(double(value)), &exponent);
  (void)magnitude;
  const double step = std::ldexp(1., std::max(-133,exponent-8));
  const double quotient = std::fabs(double(value))/step;
  double integer = std::floor(quotient);
  const double fraction = quotient-integer;
  if (fraction > .5 || (fraction == .5 && std::fmod(integer,2.) != 0.)) ++integer;
  return std::copysign(integer*step, value);
}

int main(int argc, char** argv)
{
  if (argc == 2 && std::strcmp(argv[1],"--standard-shape") == 0) {
    std::printf("Bounded first standard shape only: repeat=1, not the standard repeat=100 sweep\n");
    return run_case(1,8192,8192,512) ? 0 : 1;
  }
  if (argc != 1) return 1;
  bool ok = true;
  std::vector<uint8_t> all_codes(64), packed;
  for (int code = 0; code < 64; ++code) {
    all_codes[code] = uint8_t(code);
    const float expected = float(code&32 ? -positive[code&31] : positive[code]);
    ok &= decode_fp6(uint8_t(code)) == expected;
    if (code == 32) ok &= std::signbit(decode_fp6(uint8_t(code)));
  }
  pack_codes(all_codes, packed);
  for (int group = 0; group < 16; ++group) {
    uint32_t word = 0;
    for (int element = 0; element < 4; ++element)
      word |= uint32_t(all_codes[group*4+element]) << (element*6);
    for (int byte = 0; byte < 3; ++byte)
      ok &= packed[group*3+byte] == uint8_t(word >> (byte*8));
  }
  for (int code = 0; code < 64; ++code)
    ok &= unpack_code(packed.data(),code) == code;
  for (int code = 0; code < 255; ++code)
    ok &= double(decode_scale(uint8_t(code))) == std::pow(2.,code-127);
  ok &= std::isnan(decode_scale(255));
  ok &= from_bf16(to_bf16(1.f+1.f/256.f)) == 1.f;
  ok &= from_bf16(to_bf16(1.f+3.f/256.f)) == 1.f+1.f/64.f;
  ok &= std::signbit(from_bf16(to_bf16(-0.f)));
  ok &= std::isnan(from_bf16(to_bf16(std::numeric_limits<float>::quiet_NaN())));

  double max_error = 0.;
  // Rectangular and >32-column cases exercise partial tiles, packing at row
  // boundaries, all signed FP6 codes, row/block-varying scales and beta*C.
  for (int columns : {5,37}) {
    Matrices p(3,columns,256,1.25f,-.5f);
    std::vector<uint8_t> acodes(size_t(p.m)*p.k), bcodes(size_t(p.n)*p.k);
    for (size_t i = 0; i < acodes.size(); ++i) acodes[i] = uint8_t((i*11+5)%64);
    for (size_t i = 0; i < bcodes.size(); ++i) bcodes[i] = uint8_t((i*17+23)%64);
    pack_codes(acodes,p.a); pack_codes(bcodes,p.b);
    for (size_t i = 0; i < p.ascale.size(); ++i) p.ascale[i] = uint8_t(124+i%7);
    for (size_t i = 0; i < p.bscale.size(); ++i) p.bscale[i] = uint8_t(124+(i*3)%7);
    for (size_t i = 0; i < p.d.size(); ++i) p.d[i] = to_bf16(float(int(i%13)-6)/8.f);
    for (int iteration = 0; iteration < 3; ++iteration) {
      std::vector<double> expected(p.d.size());
      for (int column = 0; column < p.n; ++column)
        for (int row = 0; row < p.m; ++row) {
          double sum = 0.;
          for (int inner = 0; inner < p.k; ++inner)
            sum += oracle_element(p.a,p.ascale,row,inner,p.k)*
                   oracle_element(p.b,p.bscale,column,inner,p.k);
          const size_t index = size_t(column)*p.m+row;
          const long double value = (long double)p.alpha*sum +
                                    (long double)p.beta*from_bf16(p.d[index]);
          expected[index] = oracle_bf16(float(value));
        }
      matmul(p);
      for (size_t index = 0; index < p.d.size(); ++index) {
        const double got = from_bf16(p.d[index]);
        max_error = std::max(max_error,std::fabs(got-expected[index]));
        ok &= std::isfinite(got) && got == expected[index];
      }
    }
  }
  // Actual dot products checked analytically for source's uniform fill.
  for (int k : {128,512,1024,2048,4096,8192}) {
    Matrices uniform(2,3,k);
    matmul(uniform);
    ok &= verify_uniform(uniform);
  }
  std::printf("Independent table/double GEMM and numeric BF16 oracle: max output error %.9g\n",max_error);
  std::printf("All FP6 codes, UE8M0 scales, packed bytes, BF16 ties and analytical GEMM: %s\n",ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
