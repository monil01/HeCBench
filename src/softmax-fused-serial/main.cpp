#include <chrono>
#include <cstdio>
#include <cstring>
#include <new>
#include <climits>
#include "softmax.h"

static bool native_check(const std::vector<uint16_t>& output,
                         const std::vector<uint16_t>& expected, Dtype dtype) {
  bool ok=true;
  size_t nonfinite=0;
  float maximum_error=0.f;
  for (size_t i=0; i<output.size(); ++i) {
    const float a=decode(output[i],dtype), b=decode(expected[i],dtype);
    if (!std::isfinite(a) || !std::isfinite(b)) ++nonfinite;
    const float error=std::fabs(a-b);
    // Exact source native predicate: NaN differences do not satisfy >1e-3.
    if (error>1e-3f) {
      if (ok) std::printf("Mismatch at index %zu: %f %f\n",i,a,b);
      ok=false;
    }
    maximum_error=std::fmax(maximum_error,error);
  }
  std::printf("Check: max finite error %.9g; nonfinite pairs %zu (source predicate retained)\n",maximum_error,nonfinite);
  std::puts(ok ? "PASS" : "FAIL");
  return ok;
}
static bool run_case(const Shape& s, int pad, Dtype dtype, int repeat, bool inject) {
  std::printf("Variant %s pad=%d: %d %d %d %d repeat=%d\n",
              dtype==Half ? "Half" : "BFloat16",pad,s.batches,s.heads,s.query,s.key,repeat);
  std::fflush(stdout);
  const Data data=initialize(s,dtype);
  std::vector<uint16_t> output(data.input.size()), expected(data.input.size());
  const float scale=1.f/std::sqrt(float(s.key));
  fused_host(output,data,scale,s,pad,dtype); // original untimed invocation
  reference(expected,data,scale,s,pad,dtype);
  if (inject) output.back()=encode(2.f,dtype);
  bool ok=native_check(output,expected,dtype);
  std::fflush(stdout);
  const auto start=std::chrono::steady_clock::now();
  for (int i=0; i<repeat; ++i) fused_host(output,data,scale,s,pad,dtype);
  const auto end=std::chrono::steady_clock::now();
  std::printf("Average kernel execution time: %f (ms) [serial host]\n",
              std::chrono::duration<double,std::milli>(end-start).count()/repeat);
  // Observe final output and preserve any earlier injected failure.
  ok=native_check(output,expected,dtype) && ok;
  std::fflush(stdout);
  return ok;
}
int main(int argc, char** argv) {
  const bool inject=argc==7 && std::strcmp(argv[6],"--inject-failure")==0;
  if (argc!=6 && !inject) {
    std::printf("Usage: %s <batch> <head> <query length> <key length> <repeat>\n",argv[0]);
    return 1;
  }
  Shape s{std::atoi(argv[1]),std::atoi(argv[2]),std::atoi(argv[3]),std::atoi(argv[4])};
  const int repeat=std::atoi(argv[5]);
  int power=1;
  if (s.key<2 || s.key>1024 || s.batches<=0 || s.heads<=0 || s.query<=0 || repeat<=0) return 1;
  if (size_t(s.batches)*s.heads>size_t(INT_MAX)/s.query) return 1;
  while (power<s.key) power*=2;
  const int width=std::min(power,32), warp_batch=power<=128 ? 2 : 1;
  if (s.query%((128/width)*warp_batch)!=0 || (power>=128 && s.key%4!=0)) {
    std::fprintf(stderr,"Invalid source launch shape/alignment\n");
    return 1;
  }
  bool ok=true;
  try {
    ok=run_case(s,0,Half,repeat,inject) && ok;
    ok=run_case(s,1,Half,repeat,inject) && ok;
    ok=run_case(s,0,BFloat16,repeat,inject) && ok;
    ok=run_case(s,1,BFloat16,repeat,inject) && ok;
  } catch (const std::bad_alloc&) { std::fprintf(stderr,"Allocation failed\n"); return 1; }
  std::puts(ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
