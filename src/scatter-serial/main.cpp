#include <chrono>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <vector>
#include "kernel.h"
#include "audit.h"

// Original scatter driver template: distinct host/source/index/output/reference
// and device-projection buffers; original RNG, identities, copies and CPU fold.
template<typename scalar_t, ReductionType REDUCE>
bool scatter(int64_t num_elems, int repeat, int type) {
  const int64_t out_size = num_elems / 2;
  const size_t src_bytes = size_t(num_elems) * sizeof(scalar_t);
  const size_t idx_bytes = size_t(num_elems) * sizeof(int64_t);
  const size_t out_bytes = size_t(out_size) * sizeof(scalar_t);
  std::vector<int64_t> h_idx(num_elems), d_idx(num_elems);
  std::vector<scalar_t> h_src(num_elems), h_out(out_size), h_ref(out_size);
  std::vector<scalar_t> d_src(num_elems), d_out(out_size);
  srand(123);
  for (int64_t i = 0; i < num_elems; ++i) {
    h_idx[i] = rand() % out_size;
    h_src[i] = rand() % 2 ? 1 : -1;
  }
  memcpy(d_idx.data(), h_idx.data(), idx_bytes);
  memcpy(d_src.data(), h_src.data(), src_bytes);
  int64_t sizes[] = {num_elems};
  int64_t strides[] = {1};
  TensorInfo<int64_t,int64_t> info(d_idx.data(),1,sizes,strides);
  int B = 1;
  int E = int(num_elems);
  int K = int(num_elems / (B * E));
  int N = int(out_size);
  for (int64_t i = 0; i < out_size; ++i)
    h_ref[i] = h_out[i] = Reducer<scalar_t,REDUCE>::init();
  audit_begin(h_idx.data(), h_src.data(), d_idx.data(), d_src.data(),
              num_elems, type, REDUCE, repeat);
  int64_t time = 0;
  for (int r = 0; r < repeat; ++r) {
    memcpy(d_out.data(), h_out.data(), out_bytes);
    auto start = std::chrono::steady_clock::now();
    scatter_kernel<scalar_t,REDUCE>(d_src.data(),info,d_out.data(),E,K,N,int(num_elems));
    auto end = std::chrono::steady_clock::now();
    time += std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
    audit_output(d_out.data(),r); // read-only all-word validation outside timing
  }
  printf("Average execution time of kernel: %f (us)\n", (time * 1e-3f) / repeat);
  memcpy(h_out.data(), d_out.data(), out_bytes);
  for (int64_t i = 0; i < num_elems; ++i)
    Reducer<scalar_t,REDUCE>::update(h_ref[h_idx[i]],h_src[i]);
  bool ok = true;
  for (int64_t i = 0; i < out_size; ++i) {
    // Deliberately retain the original one-sided cast-to-double criterion.
    if ((double)h_out[i] - (double)h_ref[i] > 1e-3) { ok = false; break; }
  }
  printf("%s\n\n",ok ? "PASS" : "FAIL");
  audit_end(h_ref.data(),h_out.data());
  return ok;
}

static bool parse(const char *text, int64_t low, int64_t high, int64_t &value) {
  if (!text || !*text) return false;
  for (const char *p=text; *p; ++p) if (*p<'0' || *p>'9') return false;
  errno=0; char *end=nullptr;
  long long v=strtoll(text,&end,10);
  if (errno || *end || v<low || v>high) return false;
  value=v; return true;
}
#define RUN(T,R,ID) ok = scatter<T,R>(n,int(repeats),ID) && ok
int main(int argc,char **argv) {
  int64_t n=0,repeats=0;
  if (argc!=3 || !parse(argv[1],2,INT_MAX-255,n) ||
      !parse(argv[2],1,INT_MAX,repeats)) {
    fprintf(stderr,"Usage: %s <number of elements> <repeat>\n",argv[0]);
    return 1;
  }
  try {
    bool ok=true;
    printf("INT32 scatter (mul, div, sum, min, max)\n");
    RUN(int32_t,MUL,0); RUN(int32_t,DIV,0); RUN(int32_t,SUM,0); RUN(int32_t,MIN,0); RUN(int32_t,MAX,0);
    printf("INT64 scatter (mul, div, sum, min, max)\n");
    RUN(int64_t,MUL,1); RUN(int64_t,DIV,1); RUN(int64_t,SUM,1); RUN(int64_t,MIN,1); RUN(int64_t,MAX,1);
    printf("FP32 scatter (mul, div, sum, min, max)\n");
    RUN(float,MUL,2); RUN(float,DIV,2); RUN(float,SUM,2); RUN(float,MIN,2); RUN(float,MAX,2);
    printf("FP64 scatter (mul, div, sum, min, max)\n");
    RUN(double,MUL,3); RUN(double,DIV,3); RUN(double,SUM,3); RUN(double,MIN,3); RUN(double,MAX,3);
    return ok?0:1;
  } catch (const std::exception &e) {
    fprintf(stderr,"scatter: %s\n",e.what()); return 1;
  }
}
