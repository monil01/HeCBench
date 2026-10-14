#define main softmax_native_main
#include "main.cpp"
#undef main
#include <cfloat>

// Mathematical conversions independent of the production bit algorithms.
static double math_decode(uint16_t value, Dtype dtype) {
  const int mbits=dtype==Half ? 10 : 7;
  const int e=(value>>mbits)&(dtype==Half ? 31 : 255);
  const int m=value&((1<<mbits)-1);
  const int bias=dtype==Half ? 15 : 127;
  double v;
  if (e==(dtype==Half ? 31 : 255)) v=m ? NAN : INFINITY;
  else v=std::ldexp(double(e ? (1<<mbits)+m : m),(e ? e-bias : 1-bias)-mbits);
  return value&0x8000 ? -v : v;
}
static uint16_t math_encode(double v, Dtype dtype) {
  const uint16_t sign=std::signbit(v) ? 0x8000 : 0;
  const int mbits=dtype==Half ? 10 : 7, bias=dtype==Half ? 15 : 127;
  const int minexp=1-bias, maxexp=bias;
  const uint16_t inf=dtype==Half ? 0x7c00 : 0x7f80;
  if (std::isnan(v)) return sign|inf|1;
  if (std::isinf(v)) return sign|inf;
  const double a=std::fabs(v);
  if (!a) return sign;
  int e;
  std::frexp(a,&e);
  --e;
  if (e<minexp) return uint16_t(sign|uint16_t(std::nearbyint(std::ldexp(a,mbits-minexp))));
  if (e>maxexp) return sign|inf;
  int significand=int(std::nearbyint(std::ldexp(a,mbits-e)));
  if (significand==(2<<mbits)) { significand>>=1; ++e; }
  if (e>maxexp) return sign|inf;
  return uint16_t(sign|((e+bias)<<mbits)|(significand-(1<<mbits)));
}
static bool quantization() {
  bool ok=true;
  struct Known { float value; Dtype dtype; uint16_t bits; };
  const Known cases[]={{1.f,Half,0x3c00},{-0.f,Half,0x8000},
    {1.f+0x1p-11f,Half,0x3c00},{1.f+3*0x1p-11f,Half,0x3c02},
    {0x1p-24f,Half,1},{0x1p-25f,Half,0},{3*0x1p-25f,Half,2},
    {65504.f,Half,0x7bff},{65520.f,Half,0x7c00},
    {1.f+0x1p-8f,BFloat16,0x3f80},{1.f+3*0x1p-8f,BFloat16,0x3f82},
    {0x1p-133f,BFloat16,1},{0x1p-134f,BFloat16,0},{3*0x1p-134f,BFloat16,2},
    {-0.f,BFloat16,0x8000},{INFINITY,BFloat16,0x7f80}};
  for (const auto& test:cases) if (encode(test.value,test.dtype)!=test.bits) ok=false;
  if (encode_initial(-1.+0x1p-12+0x1p-35,Half)!=0xbbff ||
      encode_initial(-1.+0x1p-9+0x1p-35,BFloat16)!=0xbf7f) ok=false;
  for (Dtype dtype:{Half,BFloat16}) {
    for (uint32_t bits=0; bits<65536; ++bits) {
      const double expected=math_decode(uint16_t(bits),dtype);
      const float actual=decode(uint16_t(bits),dtype);
      if (std::isnan(expected)) { if (!std::isnan(actual)) ok=false; }
      else if (double(actual)!=expected || std::signbit(actual)!=std::signbit(expected) || encode(actual,dtype)!=bits) ok=false;
    }
    // Dense float inputs and adjacent target midpoints check rounding/carry.
    for (uint32_t bits=0; bits<65536; ++bits) {
      double low=math_decode(uint16_t(bits),dtype);
      double high=math_decode(uint16_t((bits+1)&65535),dtype);
      if (!std::isfinite(low) || !std::isfinite(high)) continue;
      const float midpoint=float((low+high)*.5);
      const double exact_midpoint=(low+high)*.5;
      for (double v:{exact_midpoint,std::nextafter(exact_midpoint,-INFINITY),std::nextafter(exact_midpoint,INFINITY)})
        if (encode_initial(v,dtype)!=math_encode(v,dtype)) ok=false;
      for (float v:{midpoint,std::nextafter(midpoint,-INFINITY),std::nextafter(midpoint,INFINITY)})
        if (encode(v,dtype)!=math_encode(v,dtype)) ok=false;
    }
  }
  std::printf("Known RNE/subnormal/overflow and exhaustive uint16 decode/rounding: %s\n",ok ? "PASS" : "FAIL");
  return ok;
}
static bool fp32_probes() {
  float lane[32];
  lane[0]=1.f;
  for (int i=1; i<32; ++i) lane[i]=1e-8f;
  bool ok=float_bits(lane_sum(lane,32))==0x3f800000;
  float sums[32];
  for (int width:{4,32}) {
    sums[0]=16777216.f;
    for (int i=1; i<width; ++i) sums[i]=1.f;
    xor_sum(sums,width);
    const uint32_t literal=width==4 ? 0x4b800001 : 0x4b80000f;
    for (int i=0; i<width; ++i) if (float_bits(sums[i])!=literal) ok=false;
  }
  std::printf("Literal FP32 sequential-lane and simultaneous XOR bit probes: %s\n",ok ? "PASS" : "FAIL");
  return ok;
}
static bool rng_order() {
  const Shape s{2,3,16,16};
  bool ok=true;
  for (Dtype dtype:{Half,BFloat16}) {
    const Data got=initialize(s,dtype);
    const int after=std::rand();
    const size_t r=rows(s), n=r*s.key;
    std::vector<uint8_t> masks(n);
    std::vector<uint16_t> values(n);
    std::vector<int> outliers(r);
    std::srand(123);
    for (size_t row=0; row<r; ++row) {
      const int draw=std::rand()%(s.key/2);
      for (int k=0; k<s.key; ++k) masks[row*s.key+k]=uint8_t(k<draw);
    }
    for (size_t i=0; i<n; ++i) {
      const double original=(std::rand()/float(RAND_MAX))*2.0-1.0;
      values[i]=math_encode(original,dtype);
    }
    for (size_t i=0; i<r; ++i) outliers[i]=std::rand()%s.key;
    for (int k=0; k<s.query; ++k) for (int j=0; j<s.batches*s.heads; ++j) {
      const size_t i=size_t(j)*s.key+outliers[size_t(j)*s.query+k];
      values[i]=math_encode(float(math_decode(values[i],dtype))*20.f,dtype);
    }
    if (got.mask!=masks || got.input!=values || after!=std::rand()) ok=false;
  }
  std::printf("Source CPU full mask/input/outlier RNG replay incl unused draws: %s\n",ok ? "PASS" : "FAIL");
  return ok;
}
static bool math_cases() {
  bool ok=true;
  const Shape shapes[]={{2,3,32,7},{2,3,16,16},{2,2,8,32},{1,2,8,64},
                        {2,2,8,128},{2,2,4,256},{1,2,4,1024}};
  for (const auto& s:shapes) for (Dtype dtype:{Half,BFloat16}) for (int pad:{0,1}) {
    Data data;
    data.input.resize(rows(s)*s.key);
    data.mask.resize(data.input.size());
    for (size_t i=0; i<data.input.size(); ++i)
      data.input[i]=encode(float(int((i*17)%41)-20)*.125f,dtype);
    for (size_t r=0; r<rows(s); ++r) for (int k=0; k<s.key; ++k)
      data.mask[r*s.key+k]=r%5==0 ? 1 : uint8_t((k%3==0) ? 1 : (k%7==0 ? 2 : 0));
    std::vector<uint16_t> out(data.input.size()), cpu(out.size());
    const float scale=1.f/std::sqrt(float(s.key));
    fused_host(out,data,scale,s,pad,dtype);
    reference(cpu,data,scale,s,pad,dtype);
    double worst=0.;
    for (size_t row=0; row<rows(s); ++row) {
      // Independently reconstruct reference.h's batch/query mask offsets.
      const size_t batch=row/(size_t(s.heads)*s.query), query=row%s.query;
      const size_t mr=(pad==1 ? query : batch*s.query+query)*s.key;
      std::vector<double> v(s.key);
      double maximum=-10000., total=0.;
      bool full=true;
      for (int k=0; k<s.key; ++k) {
        if (data.mask[mr+k]!=1) full=false;
        v[k]=data.mask[mr+k]==1 ? -10000. : math_decode(data.input[row*s.key+k],dtype)*double(scale);
        maximum=std::max(maximum,v[k]);
      }
      for (double& x:v) { x=std::exp(x-maximum); total+=x; }
      for (int k=0; k<s.key; ++k) {
        const double expected=math_decode(math_encode(full ? 0. : v[k]/total,dtype),dtype);
        const double actual=decode(out[row*s.key+k],dtype);
        const double error=std::fabs(actual-expected);
        worst=std::max(worst,error);
        if (!std::isfinite(actual) || error>1e-3 || std::fabs(actual-decode(cpu[row*s.key+k],dtype))>1e-3) ok=false;
        if (full && out[row*s.key+k]!=0) ok=false;
      }
    }
    std::printf("Math/sourceCPU key=%d %s pad=%d max error %.9g\n",s.key,dtype==Half ? "Half" : "BFloat16",pad,worst);
  }
  return ok;
}
int main() {
  bool ok=quantization();
  ok=fp32_probes() && ok;
  ok=rng_order() && ok;
  ok=math_cases() && ok;
  std::vector<uint16_t> expected{encode(0.f,Half)}, bad{encode(2.f,Half)};
  ok=!native_check(bad,expected,Half) && ok;
  bad[0]=encode(NAN,Half);
  ok=native_check(bad,expected,Half) && ok; // source NaN blind spot documented
  std::puts(ok ? "ACCURACY PASS" : "ACCURACY FAIL");
  return ok ? 0 : 1;
}
