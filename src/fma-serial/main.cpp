#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "kernels.h"
#include "reference.h"

template <typename T> static bool run_case(int NA, int NC, int C, int num_ops, int repeat, const char* label) {
  std::vector<T> a((size_t)NA*C), b(C), c((size_t)NC*C), ref((size_t)NC*C);
  std::vector<int> ii(num_ops), oi(num_ops);
  std::srand(123);
  for (auto& x : a) x = (T)(std::rand() % 5);
  for (auto& x : b) x = (T)(std::rand() % 3 - 1);
  for (int i = 0; i < num_ops; ++i) { ii[i] = std::rand() % NA; oi[i] = i; }
  auto reset = [&] { std::fill(c.begin(),c.end(),T(0)); };
  reference<T>(a.data(),b.data(),ref.data(),ii.data(),oi.data(),num_ops,C,NA,NC);
  auto matches = [&] {
    for(size_t i=0;i<c.size();++i)
      if(!std::isfinite(double(c[i]))||std::fabs(double(c[i])-double(ref[i]))>1e-3)return false;
    return true;
  };
  reset();fma_basic(a.data(),b.data(),c.data(),ii.data(),oi.data(),num_ops,C,NA,NC);
  bool ok=matches();
  reset();fma_rowwise(a.data(),b.data(),c.data(),ii.data(),oi.data(),num_ops,C,NA,NC);
  ok=matches()&&ok;
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  double time = 0;
  for (int r=0;r<repeat;++r) {
    reset();auto s=std::chrono::steady_clock::now();
    fma_basic(a.data(),b.data(),c.data(),ii.data(),oi.data(),num_ops,C,NA,NC);
    auto e=std::chrono::steady_clock::now();time+=std::chrono::duration_cast<std::chrono::nanoseconds>(e-s).count();
  }
  std::printf("Average execution time of basic kernel: %f (us)\n", (time * 1e-3) / repeat);
  time=0;
  for (int r=0;r<repeat;++r) {
    reset();auto s=std::chrono::steady_clock::now();
    fma_rowwise(a.data(),b.data(),c.data(),ii.data(),oi.data(),num_ops,C,NA,NC);
    auto e=std::chrono::steady_clock::now();time+=std::chrono::duration_cast<std::chrono::nanoseconds>(e-s).count();
  }
  std::printf("Average execution time of rowwise kernel: %f (us)\n",(time*1e-3)/repeat);
  return ok;
}
int main(int argc, char** argv) {
  if (argc != 6) { std::printf("Usage: %s <NA> <NC> <C> <num_ops> <repeat>\n", argv[0]); return 1; }
  int NA=std::atoi(argv[1]), NC=std::atoi(argv[2]), C=std::atoi(argv[3]), num_ops=std::atoi(argv[4]), repeat=std::atoi(argv[5]);
  if (num_ops > NC) { std::printf("Error: Number of operations is larger than number of rows in C\n"); return 1; }
  bool ok=true;
  for(int i=0;i<2;++i) {
    std::printf("FP16 FMA\n");ok=run_case<Half>(NA,NC,C,num_ops,repeat,"FP16")&&ok;
    std::printf("BF16 FMA\n");ok=run_case<BFloat16>(NA,NC,C,num_ops,repeat,"BF16")&&ok;
    std::printf("FP32 FMA\n");ok=run_case<float>(NA,NC,C,num_ops,repeat,"FP32")&&ok;
    std::printf("FP64 FMA\n");ok=run_case<double>(NA,NC,C,num_ops,repeat,"FP64")&&ok;
  }
  return ok?0:1;
}
