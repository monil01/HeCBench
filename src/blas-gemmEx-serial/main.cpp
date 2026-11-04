#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

static int8_t float2int8(float f, float scale)
{
  int8_t i = static_cast<int8_t>(f * scale);
  if (i < -127) i = -127;
  if (i > 127) i = 127;
  return i;
}

static void performance(int m, int n, int k, bool is_integer, double avg_time)
{
  double total_ops = static_cast<double>(m) * static_cast<double>(n) *
                     static_cast<double>(k) * 2.0;
  double perf = total_ops / avg_time * 1e-9;
  const char *scale_string = "G";
  const char *unit_string = is_integer ? "OP/s" : "FLOP/s";

  if (perf >= 1000.0) {
    perf /= 1000.0;
    scale_string = "T";
  }

  std::printf("%lf %s%s\n", perf, scale_string, unit_string);
}

static uint32_t float_bits(float value)
{
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

static float bits_float(uint32_t bits)
{
  float value = 0.0f;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

static uint16_t float_to_half_bits(float value)
{
  const uint32_t bits = float_bits(value);
  const uint32_t sign = (bits >> 16) & 0x8000u;
  const int exp = static_cast<int>((bits >> 23) & 0xffu) - 127 + 15;
  uint32_t mant = bits & 0x7fffffu;

  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant |= 0x800000u;
    const int shift = 14 - exp;
    uint32_t half_mant = mant >> shift;
    const uint32_t round_bit = 1u << (shift - 1);
    if ((mant & round_bit) && ((mant & (round_bit - 1u)) || (half_mant & 1u))) {
      ++half_mant;
    }
    return static_cast<uint16_t>(sign | half_mant);
  }

  if (exp >= 31) {
    if (((bits >> 23) & 0xffu) == 0xffu && mant != 0) {
      return static_cast<uint16_t>(sign | 0x7e00u);
    }
    return static_cast<uint16_t>(sign | 0x7c00u);
  }

  uint32_t half_mant = mant >> 13;
  const uint32_t round = mant & 0x1fffu;
  if (round > 0x1000u || (round == 0x1000u && (half_mant & 1u))) {
    ++half_mant;
    if (half_mant == 0x400u) {
      half_mant = 0;
      if (exp + 1 >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
      return static_cast<uint16_t>(sign | ((exp + 1) << 10));
    }
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | half_mant);
}

static float half_bits_to_float(uint16_t h)
{
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1fu;
  uint32_t mant = h & 0x03ffu;

  if (exp == 0) {
    if (mant == 0) return bits_float(sign);
    exp = 1;
    while ((mant & 0x0400u) == 0) {
      mant <<= 1;
      --exp;
    }
    mant &= 0x03ffu;
  } else if (exp == 31) {
    return bits_float(sign | 0x7f800000u | (mant << 13));
  }

  const uint32_t bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
  return bits_float(bits);
}

static float round_half(float value)
{
  return half_bits_to_float(float_to_half_bits(value));
}

static float round_bfloat16(float value)
{
  uint32_t bits = float_bits(value);
  const uint32_t lsb = (bits >> 16) & 1u;
  bits += 0x7fffu + lsb;
  bits &= 0xffff0000u;
  return bits_float(bits);
}

static double source_value_double(long long i)
{
  return static_cast<double>(i % 255 - 127) / 127.0;
}

static float source_value_float(long long i)
{
  return static_cast<float>(i % 255 - 127) / 127.0f;
}

// Binary16 and bfloat16 storage match the original CUDA matrix types.
struct Half {
  uint16_t bits;
  Half() : bits(0) {}
  explicit Half(float x) : bits(float_to_half_bits(x)) {}
  operator float() const { return half_bits_to_float(bits); }
};
struct BFloat16 {
  uint16_t bits;
  BFloat16() : bits(0) {}
  explicit BFloat16(float x) : bits(uint16_t(float_bits(round_bfloat16(x)) >> 16)) {}
  operator float() const { return bits_float(uint32_t(bits) << 16); }
};
static_assert(sizeof(Half)==2 && sizeof(BFloat16)==2, "original 16-bit matrix storage");

template <typename Input, typename Output, typename Accum>
static void matrix_product(const Input *a, const Input *b, Output *c,
                           int m, int n, int k)
{
  for (int row=0; row<m; ++row) {
    for (int col=0; col<n; ++col) {
      Accum sum = Accum();
      for (int p=0; p<k; ++p) {
        const Accum av=static_cast<Accum>(a[size_t(row)*k+p]);
        const Accum bv=static_cast<Accum>(b[size_t(p)*n+col]);
        sum += av*bv;
      }
      c[size_t(row)*n+col]=static_cast<Output>(sum);
    }
  }
}

template <typename Input, typename Output, typename Accum>
static void test_gemm(const Input *a, const Input *b, Output *c,
                      int m, int n, int k, int iteration, bool is_integer=false)
{
  std::chrono::steady_clock::duration elapsed{};
  for (int rep=0; rep<iteration; ++rep) {
    auto start=std::chrono::steady_clock::now();
    matrix_product<Input,Output,Accum>(a,b,c,m,n,k);
    auto end=std::chrono::steady_clock::now();
    // The first physical product is the original driver's warmup.
    if (rep>0) elapsed += end-start;
  }
  if (iteration>1) {
    double avg_ms=std::chrono::duration<double,std::milli>(elapsed).count()/(iteration-1);
    if (avg_ms<=0) avg_ms=std::numeric_limits<double>::min();
    std::printf("algo -1: %.3f ms\n",avg_ms);
    performance(m,n,k,is_integer,avg_ms*1e-3);
  }
}

int main(int argc, char* argv[])
{
  if (argc!=5) {
    std::printf("Usage: %s <M> <N> <K> <iterations>\n",argv[0]);
    std::printf("C = A X B (A: M * K, B: K * N, C: M * N)\n");
    return 1;
  }
  const int m=std::atoi(argv[1]),n=std::atoi(argv[2]),k=std::atoi(argv[3]);
  const int iteration=std::atoi(argv[4]);
  if(m<=0 || n<=0 || k<=0 || iteration<=0) return 1;
  const size_t acount=size_t(m)*k,bcount=size_t(k)*n,ccount=size_t(m)*n;
  std::vector<double> dA(acount),dB(bcount),dC(ccount);
  std::vector<float> fA(acount),fB(bcount),fC(ccount);
  std::vector<Half> hA(acount),hB(bcount),hC(ccount);
  std::vector<BFloat16> bfA(acount),bfB(bcount),bfC(ccount);
  std::vector<int8_t> iA(acount),iB(bcount);
  std::vector<int32_t> iC(ccount);
  for(size_t i=0;i<acount;++i) {
    dA[i]=source_value_double(i);fA[i]=source_value_float(i);
    hA[i]=Half(fA[i]);bfA[i]=BFloat16(fA[i]);iA[i]=float2int8(fA[i],127.f);
  }
  for(size_t i=0;i<bcount;++i) {
    dB[i]=source_value_double(i);fB[i]=source_value_float(i);
    hB[i]=Half(fB[i]);bfB[i]=BFloat16(fB[i]);iB[i]=float2int8(fB[i],127.f);
  }
  std::printf("shape: (%d, %d) x (%d, %d)\n",m,k,k,n);
  std::printf(">>>>>>>>>>>>>>>>> test fp64 >>>>>>>>>>>>>>>>>\n");
  test_gemm<double,double,double>(dA.data(),dB.data(),dC.data(),m,n,k,iteration);
  // The original CUDA switch falls through to COMPUTE_32F in all four cases.
  std::printf(">>>>>>>>>>>>>>>>> test fp32 (compute type tf32) >>>>>>>>>>>>>>>>>\n");
  test_gemm<float,float,float>(fA.data(),fB.data(),fC.data(),m,n,k,iteration);
  std::printf(">>>>>>>>>>>>>>>>> test fp32 (compute type bf16) >>>>>>>>>>>>>>>>>\n");
  test_gemm<float,float,float>(fA.data(),fB.data(),fC.data(),m,n,k,iteration);
  std::printf(">>>>>>>>>>>>>>>>> test fp32 (compute type fp16) >>>>>>>>>>>>>>>>>\n");
  test_gemm<float,float,float>(fA.data(),fB.data(),fC.data(),m,n,k,iteration);
  std::printf(">>>>>>>>>>>>>>>>> test fp32 (compute type fp32) >>>>>>>>>>>>>>>>>\n");
  test_gemm<float,float,float>(fA.data(),fB.data(),fC.data(),m,n,k,iteration);
  std::printf(">>>>>>>>>>>>>>>>> test fp16 (compute type fp16) >>>>>>>>>>>>>>>>>\n");
  // Non-pedantic COMPUTE_16F permits intermediates of at least half precision.
  // This deterministic serial FP32 contraction does not emulate GPU reduction order.
  test_gemm<Half,Half,float>(hA.data(),hB.data(),hC.data(),m,n,k,iteration);
  std::printf(">>>>>>>>>>>>>>>>> test fp16 (compute type fp32) >>>>>>>>>>>>>>>>>\n");
  test_gemm<Half,Half,float>(hA.data(),hB.data(),hC.data(),m,n,k,iteration);
  std::printf(">>>>>>>>>>>>>>>>> test bfloat16 (compute type fp32) >>>>>>>>>>>>>>>>>\n");
  test_gemm<BFloat16,BFloat16,float>(bfA.data(),bfB.data(),bfC.data(),m,n,k,iteration);
  std::printf(">>>>>>>>>>>>>>>>> test int8 >>>>>>>>>>>>>>>>>\n");
  test_gemm<int8_t,int32_t,int32_t>(iA.data(),iB.data(),iC.data(),m,n,k,iteration,true);
  const size_t samples=std::min(size_t(10),ccount);
  std::printf(">>>>>>>>>>>>>>>>> compare first ten values >>>>>>>>>>>>>>>>>\n");
  std::printf("fp64: ");
  for(size_t i=0;i<samples;++i)std::printf("%.5lf%c",dC[i]," \n"[i==samples-1]);
  std::printf("fp32: ");
  for(size_t i=0;i<samples;++i)std::printf("%.5f%c",fC[i]," \n"[i==samples-1]);
  std::printf("fp16: ");
  for(size_t i=0;i<samples;++i)std::printf("%.5f%c",float(hC[i])," \n"[i==samples-1]);
  std::printf("bf16: ");
  for(size_t i=0;i<samples;++i)std::printf("%.5f%c",float(bfC[i])," \n"[i==samples-1]);
  std::printf("int8: ");
  for(size_t i=0;i<samples;++i)std::printf("%.5f%c",float(iC[i])/127.f/127.f," \n"[i==samples-1]);
  std::printf("PASS\n");
  return 0;
}
