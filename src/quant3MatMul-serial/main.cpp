#include <algorithm>
#include <chrono>
#include <climits>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "kernels.h"

constexpr int kM = 12288 * 4;
constexpr int kN = 12288;
constexpr int kMatHeight = kM / 1024 * 96;
constexpr float kExpected = -float(kM);
static_assert(kM%1024==0 && kN%256==0,"original driver requires full packed tiles");

static bool validate(const std::vector<float>& output) {
  for(float value:output)if(!std::isfinite(value)||value!=kExpected)return false;
  return true;
}
int main(int argc,char**argv) {
  if(argc!=2){std::printf("Usage: %s <repeat>\n",argv[0]);return 1;}
  char *end;errno=0;long count=std::strtol(argv[1],&end,10);
  if(errno||end==argv[1]||*end||count<1||count>INT_MAX){std::fprintf(stderr,"repeat must be positive\n");return 1;}
  int repeat=int(count);
  std::vector<float> input(kM,1.f),scale(kN,-1.f),zero(kN,0.f),output(kN);
  std::vector<half2> input_half(kM/2,half2{half(1),half(1)});
  std::vector<uint32_t> weight(size_t(kMatHeight)*kN);
  // Original kernel immediately reinterprets each stored word as unsigned.
  // Shift unsigned words to preserve its intended modulo-32-bit packing.
  constexpr uint32_t pattern=0b01001001001001001001001001001001u;
  for(int row=0;row<kMatHeight;++row)
    for(int col=0;col<kN;++col)weight[size_t(row)*kN+col]=pattern<<(row%3);
  std::fill(output.begin(),output.end(),0.f);
  quant3_float(input.data(),weight.data(),output.data(),scale.data(),zero.data(),kMatHeight,kN);
  bool ok=validate(output);std::printf("%s\n",ok?"PASS":"FAIL");
  std::fill(output.begin(),output.end(),0.f);
  quant3_half(input_half.data(),weight.data(),output.data(),scale.data(),zero.data(),kMatHeight,kN);
  bool half_ok=validate(output);ok=ok&&half_ok;std::printf("%s\n",half_ok?"PASS":"FAIL");
  auto start=std::chrono::steady_clock::now();
  for(int r=0;r<repeat;++r){
    std::fill(output.begin(),output.end(),0.f);
    quant3_float(input.data(),weight.data(),output.data(),scale.data(),zero.data(),kMatHeight,kN);
  }
  auto end_time=std::chrono::steady_clock::now();
  auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(end_time-start).count();
  std::printf("Average execution time of the kernel: %f (us)\n",ns*1e-3f/repeat);
  ok=validate(output)&&ok;
  start=std::chrono::steady_clock::now();
  for(int r=0;r<repeat;++r){
    std::fill(output.begin(),output.end(),0.f);
    quant3_half(input_half.data(),weight.data(),output.data(),scale.data(),zero.data(),kMatHeight,kN);
  }
  end_time=std::chrono::steady_clock::now();
  ns=std::chrono::duration_cast<std::chrono::nanoseconds>(end_time-start).count();
  std::printf("Average execution time of the faster kernel: %f (us)\n",ns*1e-3f/repeat);
  return validate(output)&&ok?0:1;
}
