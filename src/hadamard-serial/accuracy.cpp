#define HADAMARD_ACCURACY
#include "main.cpp"

static bool primitives() {
  size_t checked=0;
  for (int format=1;format<=2;++format) {
    const int fraction=format==1 ? 10 : 7, bias=format==1 ? 15 : 127;
    const int maxexp=format==1 ? 31 : 255;
    for (unsigned code=0;code<65536;++code) {
      const unsigned exponent=(code>>fraction)&maxexp;
      const unsigned mantissa=code&((1u<<fraction)-1);
      double expected;
      if (exponent==unsigned(maxexp)) expected=mantissa ? NAN : INFINITY;
      else if (exponent==0) expected=std::ldexp(double(mantissa),1-bias-fraction);
      else expected=std::ldexp(1.+double(mantissa)/(1u<<fraction),int(exponent)-bias);
      if (code&32768) expected=-expected;
      const float actual=decode(uint16_t(code),format);
      if (std::isnan(expected) ? !std::isnan(actual) :
          double(actual)!=expected || std::signbit(actual)!=std::signbit(expected)) return false;
      if (std::isfinite(actual) && encode(actual,format)!=code) return false;
      ++checked;
    }
    uint32_t state=123;
    for (int i=0;i<100000;++i) {
      state=state*1664525u+1013904223u;
      const float input=bit_float(state);
      const double expected=mathematical_round(input,format);
      const float actual=decode(encode(input,format),format);
      if (std::isnan(expected) ? !std::isnan(actual) :
          double(actual)!=expected || std::signbit(actual)!=std::signbit(expected)) return false;
      ++checked;
    }
  }
  printf("PASS %zu independent IEEE dtype decode/round cases (NaN class, not payload)\n",checked);
  return true;
}
static bool closed_forms() {
  size_t checked=0;
  for (int dim : {8,64,512}) for (int format=0;format<3;++format)
    for (int pattern=0;pattern<2;++pattern) {
      const float scale=1.f/std::sqrt(float(dim));
      std::vector<float> input(format ? 0 : dim),output(format ? 0 : dim),work(dim);
      std::vector<uint16_t> narrow_input(format ? dim : 0),narrow_output(format ? dim : 0);
      for (int i=0;i<dim;++i) {
        const float value=pattern==0 ? 1.f : (i==3 ? 1.f : 0.f);
        if (format) narrow_input[i]=encode(value,format); else input[i]=value;
      }
      sweep(input,narrow_input,output,narrow_output,work,1,dim,format,scale);
      for (int i=0;i<dim;++i) {
        const int overlap=i&3;
        const int parity=(overlap&1)^((overlap>>1)&1);
        const float raw=pattern==0 ? (i==0 ? dim*scale : 0.f) : (parity ? -scale : scale);
        const double expected=mathematical_round(raw,format);
        const float actual=format ? decode(narrow_output[i],format) : output[i];
        if (double(actual)!=expected) return false;
        ++checked;
      }
    }
  printf("PASS %zu exact constant/impulse Walsh outputs, all three dtypes\n",checked);
  return true;
}
int main() {
  if (!primitives() || !closed_forms()) { puts("FAIL independent Hadamard oracle"); return 1; }
  for (int dim : {8,64,512}) for (int format=0;format<3;++format)
    if (!run_case(3,dim,2,format)) return 1;
  return 0;
}
