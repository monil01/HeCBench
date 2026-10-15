// Modified 2026-10-15: preserve original FP32 Cholesky, copies and 1000 calls.
#include "types.h"
#include <cerrno>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
int main(int argc,char** argv) {
  if(argc!=2) {std::printf("Usage: %s <repeat>\n",argv[0]);return 1;}
  errno=0;char* end=nullptr;long parsed=std::strtol(argv[1],&end,10);
  if(errno || !*argv[1] || *end || parsed<1 || parsed>INT_MAX) {std::fprintf(stderr,"positive integer repeat <= INT_MAX required\n");return 1;}
  const int repeat=static_cast<int>(parsed);
  FILE* capture=nullptr;
  if(const char* path=std::getenv("DETERMINANT_CAPTURE")) {
    // At most 20MB of optional evidence, never a smaller production workload.
    if(std::uint64_t(repeat)*sizeof(Record)+sizeof(original_matrix)+16>20000000) {std::fprintf(stderr,"capture budget exceeded\n");return 2;}
    capture=std::fopen(path,"wbx");
    if(!capture) {std::perror("capture");return 2;}
    const std::uint32_t header[4]={0x44455431,DET_N,static_cast<std::uint32_t>(repeat),sizeof(Record)};
    if(std::fwrite(header,sizeof(header),1,capture)!=1 || std::fwrite(original_matrix,sizeof(original_matrix),1,capture)!=1) {std::fclose(capture);return 2;}
  }
  std::int64_t elapsed=0;Record record{};bool ok=true;
  for(int iteration=0;iteration<repeat;++iteration) {
    auto start=std::chrono::steady_clock::now();
    // The original host-to-device input copy is INSIDE the timed call.
    std::memcpy(record.matrix,original_matrix,sizeof(original_matrix));
    record.info=factor_lower(record.matrix,DET_N);
    record.product=diagonal_product(record.matrix,DET_N,record.diagonal);
    auto stop=std::chrono::steady_clock::now();
    elapsed+=std::chrono::duration_cast<std::chrono::nanoseconds>(stop-start).count();
    record.call=static_cast<std::uint32_t>(iteration);
    // Original squares only the final product; earlier observer results are evidence.
    record.result=record.product*record.product;
    ok=ok && record.info==0 && std::isfinite(record.result);
    if(capture && std::fwrite(&record,sizeof(record),1,capture)!=1) {std::fclose(capture);return 2;}
  }
  if(capture && std::fclose(capture)!=0) {std::perror("capture close");return 2;}
  std::printf("Average execution time: %f (us)\n",(elapsed*1e-3f)/repeat);
  std::printf("determinant = %f\n",record.result);
  // Unchanged strict source criterion. Nonfinite/status failures additionally fail.
  ok=ok && std::fabs(record.result-2048)<0.05f;
  std::printf("%s\n",ok?"PASS":"FAIL");
  return ok?0:1;
}
