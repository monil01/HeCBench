// Full-field source agreement and independent mathematical validation only.
// This file is not part of either timed pricing path.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <limits>
#include <string>
#ifdef BLACK_SCHOLES_SOURCE_REFERENCE
// Read-only original sources; executable/artifacts are built in the serial scope.
#include "../black-scholes-omp/blackScholesAnalyticEngineKernels.cpp"
#include "../black-scholes-omp/blackScholesAnalyticEngineKernelsCpu.cpp"
#else
#include "blackScholesAnalyticEngineKernels.cpp"
#include "blackScholesAnalyticEngineKernelsCpu.cpp"
#endif

static const optionInputStruct settings[] = {
{ CALL,  40.00,  42.00, 0.08, 0.04, 0.75, 0.35,  5.0975, 1.0e-4},
{ CALL, 100.00,  90.00, 0.10, 0.10, 0.10, 0.15,  0.0205, 1.0e-4},
{ CALL, 100.00, 100.00, 0.10, 0.10, 0.10, 0.15,  1.8734, 1.0e-4},
{ CALL, 100.00, 110.00, 0.10, 0.10, 0.10, 0.15,  9.9413, 1.0e-4},
{ CALL, 100.00,  90.00, 0.10, 0.10, 0.10, 0.25,  0.3150, 1.0e-4},
{ CALL, 100.00, 100.00, 0.10, 0.10, 0.10, 0.25,  3.1217, 1.0e-4},
{ CALL, 100.00, 110.00, 0.10, 0.10, 0.10, 0.25, 10.3556, 1.0e-4},
{ CALL, 100.00,  90.00, 0.10, 0.10, 0.10, 0.35,  0.9474, 1.0e-4},
{ CALL, 100.00, 100.00, 0.10, 0.10, 0.10, 0.35,  4.3693, 1.0e-4},
{ CALL, 100.00, 110.00, 0.10, 0.10, 0.10, 0.35, 11.1381, 1.0e-4},
{ CALL, 100.00,  90.00, 0.10, 0.10, 0.50, 0.15,  0.8069, 1.0e-4},
{ CALL, 100.00, 100.00, 0.10, 0.10, 0.50, 0.15,  4.0232, 1.0e-4},
{ CALL, 100.00, 110.00, 0.10, 0.10, 0.50, 0.15, 10.5769, 1.0e-4},
{ CALL, 100.00,  90.00, 0.10, 0.10, 0.50, 0.25,  2.7026, 1.0e-4},
{ CALL, 100.00, 100.00, 0.10, 0.10, 0.50, 0.25,  6.6997, 1.0e-4},
{ CALL, 100.00, 110.00, 0.10, 0.10, 0.50, 0.25, 12.7857, 1.0e-4},
{ CALL, 100.00,  90.00, 0.10, 0.10, 0.50, 0.35,  4.9329, 1.0e-4},
{ CALL, 100.00, 100.00, 0.10, 0.10, 0.50, 0.35,  9.3679, 1.0e-4},
{ CALL, 100.00, 110.00, 0.10, 0.10, 0.50, 0.35, 15.3086, 1.0e-4},
{ PUT,  100.00,  90.00, 0.10, 0.10, 0.10, 0.15,  9.9210, 1.0e-4},
{ PUT,  100.00, 100.00, 0.10, 0.10, 0.10, 0.15,  1.8734, 1.0e-4},
{ PUT,  100.00, 110.00, 0.10, 0.10, 0.10, 0.15,  0.0408, 1.0e-4},
{ PUT,  100.00,  90.00, 0.10, 0.10, 0.10, 0.25, 10.2155, 1.0e-4},
{ PUT,  100.00, 100.00, 0.10, 0.10, 0.10, 0.25,  3.1217, 1.0e-4},
{ PUT,  100.00, 110.00, 0.10, 0.10, 0.10, 0.25,  0.4551, 1.0e-4},
{ PUT,  100.00,  90.00, 0.10, 0.10, 0.10, 0.35, 10.8479, 1.0e-4},
{ PUT,  100.00, 100.00, 0.10, 0.10, 0.10, 0.35,  4.3693, 1.0e-4},
{ PUT,  100.00, 110.00, 0.10, 0.10, 0.10, 0.35,  1.2376, 1.0e-4},
{ PUT,  100.00,  90.00, 0.10, 0.10, 0.50, 0.15, 10.3192, 1.0e-4},
{ PUT,  100.00, 100.00, 0.10, 0.10, 0.50, 0.15,  4.0232, 1.0e-4},
{ PUT,  100.00, 110.00, 0.10, 0.10, 0.50, 0.15,  1.0646, 1.0e-4},
{ PUT,  100.00,  90.00, 0.10, 0.10, 0.50, 0.25, 12.2149, 1.0e-4},
{ PUT,  100.00, 100.00, 0.10, 0.10, 0.50, 0.25,  6.6997, 1.0e-4},
{ PUT,  100.00, 110.00, 0.10, 0.10, 0.50, 0.25,  3.2734, 1.0e-4},
{ PUT,  100.00,  90.00, 0.10, 0.10, 0.50, 0.35, 14.4452, 1.0e-4},
{ PUT,  100.00, 100.00, 0.10, 0.10, 0.50, 0.35,  9.3679, 1.0e-4},
{ PUT,  100.00, 110.00, 0.10, 0.10, 0.50, 0.35,  5.7963, 1.0e-4}
};
static unsigned long long checks = 0, failures = 0;
static long double max_math_error = 0, max_table_error = 0, max_cdf_error = 0;
static void require(bool good, const char* label, unsigned long long index = 0)
{
  ++checks;
  if (!good) {
    if (failures < 12) fprintf(stderr, "FAIL %s index=%llu\n", label, index);
    ++failures;
  }
}
static bool same(float a, float b) { return std::memcmp(&a, &b, sizeof(a)) == 0; }

// Same straight-line option construction/arithmetic as the OMP loop, not an
// independent mathematics oracle. Original CPU entry point is checked separately.
static float source_price(const optionInputStruct& v)
{
  payoffStruct payoff;
  payoff.type = v.type; payoff.strike = v.strike;
  yieldTermStruct q, r;
  q.timeYearFraction = v.t; q.forward = v.q;
  r.timeYearFraction = v.t; r.forward = v.r;
  blackVolStruct vol;
  vol.timeYearFraction = v.t; vol.volatility = v.vol;
  float variance = getBlackVolBlackVar(vol);
  float dq = getDiscountOnDividendYield(v.t, q);
  float dr = getDiscountOnRiskFreeRate(v.t, r);
  float forward = v.spot * dq / dr;
  blackCalcStruct calc;
  initBlackCalculator(calc, payoff, forward, sqrtf(variance), dr);
  return getResultVal(calc);
}

// Independent erfc-based continuous-dividend Black-Scholes equation.
// Long double exists only in this validator; production remains source FP32.
static long double normal_cdf(long double x)
{
  return 0.5L * std::erfc(-x / std::sqrt(2.0L));
}
static long double math_price(const optionInputStruct& v)
{
  long double s = v.spot, k = v.strike, t = v.t, sigma = v.vol;
  long double ds = s * std::exp(-static_cast<long double>(v.q) * t);
  long double dk = k * std::exp(-static_cast<long double>(v.r) * t);
  if (t == 0 || sigma == 0) return std::fmax(v.type == CALL ? ds-dk : dk-ds, 0.0L);
  long double st = sigma * std::sqrt(t);
  long double d1 = (std::log(s/k) + (static_cast<long double>(v.r)-v.q+sigma*sigma/2)*t)/st;
  long double d2 = d1-st;
  return v.type == CALL ? ds*normal_cdf(d1)-dk*normal_cdf(d2)
                       : dk*normal_cdf(-d2)-ds*normal_cdf(-d1);
}
static void check_math(const optionInputStruct& v, float result, unsigned long long index)
{
  long double error = std::fabs(static_cast<long double>(result)-math_price(v));
  max_math_error = std::fmax(max_math_error, error);
  require(std::isfinite(result) && error <= v.tol, "erfc price (source 1e-4)", index);
}
static void fixtures()
{
  for (unsigned i = 0; i < 37; ++i) {
    optionInputStruct v = settings[i];
    float result = source_price(v), cpu;
    getOutValOptionCpu(&v, &cpu, 0, 1);
    require(same(result,cpu), "literal source CPU bits", i);
    check_math(v, result, i);
    long double table_error = std::fabs(static_cast<long double>(result)-v.value);
    max_table_error = std::fmax(max_table_error, table_error);
    require(table_error <= v.tol, "published rounded source price", i);
  }
  normalDistStruct norm;
  initCumNormDist(norm);
  const float boundaries[] = {0, std::numeric_limits<float>::denorm_min(), FLT_MIN,
    3.7252902984e-09f, 0.84375f, 1.25f, 2.85714285714285f, 5, 6,
    std::numeric_limits<float>::infinity()};
  for (float boundary : boundaries) for (int sign : {-1,1}) {
    float x = sign*boundary;
    float near[] = {std::nextafter(x,-INFINITY), x, std::nextafter(x,INFINITY)};
    for (float y : near) {
      long double error = std::fabs(static_cast<long double>(errorFunct(norm,y))-std::erf(static_cast<long double>(y)));
      require(error <= 2e-7L, "erf branch/underflow/saturation boundary");
    }
  }
  for (int i = -120000; i <= 120000; ++i) {
    float x = i/10000.0f;
    float cdf = cumNormDistOp(norm,x);
    long double error = std::fabs(static_cast<long double>(cdf)-normal_cdf(x));
    max_cdf_error = std::fmax(max_cdf_error,error);
    require(error <= 2e-7L && cdf >= 0 && cdf <= 1, "CDF erfc grid", i+120000);
    require(std::fabs(cdf+cumNormDistOp(norm,-x)-1.0f) <= 1.2e-7f, "CDF symmetry");
    long double density = std::exp(-static_cast<long double>(x)*x/2)/std::sqrt(2*std::acos(-1.0L));
    require(std::fabs(cumNormDistDeriv(norm,x)-density) <= 2e-7L, "normal density");
  }
  const float spots[] = {1,40,100,200}, strikes[] = {1,40,100,200};
  const float rates[] = {-0.1f,0,0.1f}, times[] = {0.01f,0.1f,1}, vols[] = {0.01f,0.2f,1};
  unsigned long long cases = 0;
  for (float s : spots) for (float k : strikes) for (float q : rates)
  for (float r : rates) for (float t : times) for (float vol : vols) {
    optionInputStruct v = {CALL,k,s,q,r,t,vol,0,1e-4f};
    float call = source_price(v);
    check_math(v,call,cases);
    v.type = PUT;
    float put = source_price(v);
    check_math(v,put,cases);
    long double parity = s*std::exp(-static_cast<long double>(q)*t)-k*std::exp(-static_cast<long double>(r)*t);
    require(std::fabs(static_cast<long double>(call)-put-parity) <= v.tol, "put-call parity",cases);
    long double ds = s*std::exp(-static_cast<long double>(q)*t);
    long double dk = k*std::exp(-static_cast<long double>(r)*t);
    require(call >= -v.tol && call <= ds+v.tol && put >= -v.tol && put <= dk+v.tol, "discounted payoff bounds",cases);
    ++cases;
  }
  optionInputStruct known = {CALL,100,100,0,0.05f,1,0.2f,0,1e-4f};
  require(std::fabs(source_price(known)-10.450583572185565L) <= known.tol, "known call");
  known.type = PUT;
  require(std::fabs(source_price(known)-5.573526022256971L) <= known.tol, "known put");
  unsigned limits = 0, undefined_atm = 0;
  for (int type : {CALL,PUT}) for (float s : {90.0f,100.0f,110.0f})
  for (int limit = 0; limit < 2; ++limit) {
    optionInputStruct v = {type,100,s,0,0,limit ? 0.0f : 1.0f,limit ? 0.2f : 0.0f,0,1e-4f};
    float result = source_price(v), cpu;
    getOutValOptionCpu(&v,&cpu,0,1);
    if (s == 100) {
      // Authentic source divides 0/0 at zero stdDev and exactly ATM.
      // Preserve/report this source limitation, do not "fix" production pricing.
      require(std::isnan(result) && std::isnan(cpu), "source undefined zero-stdDev ATM");
      ++undefined_atm;
    } else { check_math(v,result,limits); require(same(result,cpu), "limiting source bits"); }
    ++limits;
  }
  for (float sigma : {0.0001f,0.001f}) {
    optionInputStruct v = {CALL,100,100,0,0,1,sigma,0,1e-4f};
    check_math(v,source_price(v),0);
  }
  printf("fixtures settings=37 controlled_pairs=%llu CDF_grid=240001 limits=%u source_undefined_ATM=%u max_CDF_abs=%.12Lg max_math_abs=%.12Lg max_rounded_table_abs=%.12Lg\n",
         cases,limits,undefined_atm,max_cdf_error,max_math_error,max_table_error);
}
static FILE* open_capture(const std::string& directory, const char* name, long expected)
{
  std::string path = directory+"/"+name;
  FILE* file = fopen(path.c_str(),"rb");
  if (!file) { perror(path.c_str()); exit(2); }
  if (fseek(file,0,SEEK_END) || ftell(file) != expected || fseek(file,0,SEEK_SET)) {
    fprintf(stderr,"Wrong full capture size: %s\n",path.c_str()); exit(2);
  }
  return file;
}
static void actual(const std::string& directory)
{
  static_assert(sizeof(optionInputStruct)==36 && sizeof(float)==4, "capture ABI");
  max_math_error = 0;
  const long total = 50000000;
  FILE* input = open_capture(directory,"inputs.bin",total*sizeof(optionInputStruct));
  FILE* kernel = open_capture(directory,"kernel.bin",total*sizeof(float));
  FILE* cpu = open_capture(directory,"cpu.bin",total*sizeof(float));
  const int block = 8192;
  optionInputStruct values[block];
  float outputs[block], cpu_outputs[block], reference[block];
  unsigned long long classes[37] = {};
  float kernel_sum = 0, cpu_sum = 0, kernel_mid = 0, cpu_mid = 0;
  long double rounded_price_sum = 0;
  for (long base = 0; base < total; base += block) {
    int n = static_cast<int>(std::fmin(block,total-base));
    if (fread(values,sizeof(*values),n,input) != static_cast<size_t>(n) ||
        fread(outputs,sizeof(*outputs),n,kernel) != static_cast<size_t>(n) ||
        fread(cpu_outputs,sizeof(*cpu_outputs),n,cpu) != static_cast<size_t>(n)) {
      fprintf(stderr,"Truncated capture\n"); exit(2);
    }
    for (int j = 0; j < n; ++j) {
      long index = base+j;
      const optionInputStruct& v = values[j];
      require(std::memcmp(&v,&settings[index%37],sizeof(v))==0, "actual authentic all-input bytes",index);
      getOutValOptionCpu(values,reference,j,n);
      require(same(outputs[j],reference[j]),"actual original CPU/kernel bits",index);
      require(same(cpu_outputs[j],reference[j]),"actual CPU/reference bits",index);
      require(same(outputs[j],source_price(v)),"actual OMP scalar pricing bits",index);
      check_math(v,outputs[j],index);
      long double table_error = std::fabs(static_cast<long double>(outputs[j])-v.value);
      require(table_error <= v.tol,"actual source table price",index);
      ++classes[index%37];
      kernel_sum += outputs[j];
      cpu_sum += cpu_outputs[j];
      rounded_price_sum += outputs[j];
      if (index == total/2) { kernel_mid = outputs[j]; cpu_mid = cpu_outputs[j]; }
    }
  }
  require(fgetc(input)==EOF && fgetc(kernel)==EOF && fgetc(cpu)==EOF,"full capture EOF");
  require(fclose(input)==0 && fclose(kernel)==0 && fclose(cpu)==0,"capture close");
  for (int i=0;i<37;++i)
    require(classes[i]==static_cast<unsigned long long>((total+36-i)/37),"all class multiplicities",i);
  printf("actual options=%ld input_fields=%ld kernel_prices=%ld cpu_prices=%ld original_CPU_bitwise=all independent_erfc=all max_math_abs=%.12Lg capture_bytes=2200000000\n",
         total,total*9,total,total,max_math_error);
  printf("native_summary kernel_sum=%.6f cpu_sum=%.6f kernel_mid=%.6f cpu_mid=%.6f rounded_price_wide_sum=%.12Lg FP32_sum_loss=%.12Lg\n",
         kernel_sum,cpu_sum,kernel_mid,cpu_mid,rounded_price_sum,rounded_price_sum-kernel_sum);
}
int main(int argc, char** argv)
{
  if (argc != 2) { fprintf(stderr,"Usage: %s --fixtures|capture-directory\n",argv[0]); return 2; }
  fixtures();
  if (std::strcmp(argv[1],"--fixtures") != 0) actual(argv[1]);
  printf("%s checks=%llu failures=%llu\n",failures ? "FAIL" : "PASS",checks,failures);
  return failures ? 1 : 0;
}

