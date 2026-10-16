#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <cerrno>
#include <climits>
#include <cstdint>
#include "kernel.h"

static FILE* capture;
static void emit(const void* p, size_t n) {
  if(capture && fwrite(p,1,n,capture)!=n) {
    std::fprintf(stderr,"FAIL capture write\n");std::exit(2);
  }
}

int main(int argc, char *argv[]) {
  if (argc != 2) {
    std::printf("Usage: ./%s <iterations>\n", argv[0]);
    return 1;
  }

  char* endarg;errno=0;
  long parsed=std::strtol(argv[1],&endarg,10);
  if(errno || !*argv[1] || *endarg || parsed<1 || parsed>INT_MAX) {
    std::fprintf(stderr,"Expected positive int iterations\n");return 1;
  }
  const int iteration = static_cast<int>(parsed);
  const int len = 256;
  const int elem_size = len * (int)sizeof(int);

  int test[len];
  int error = 0;
  int gold_odd[len];
  int gold_even[len];

  for (int i = 0; i < len; i++) {
    gold_odd[i] = len - i - 1;
    gold_even[i] = i;
  }

  std::default_random_engine generator(123);
  std::uniform_int_distribution<int> distribution(100, 9999);

  long time = 0;
  if(const char* path=std::getenv("REVERSE_CAPTURE")) {
    capture=std::fopen(path,"wbx");
    if(!capture){std::fprintf(stderr,"FAIL capture open\n");return 2;}
    const uint64_t header[3]={0x31564552434548ULL,(uint64_t)iteration,256};
    emit(header,sizeof header);
  }

  for (int i = 0; i < iteration; i++) {
    const int count = distribution(generator);

    std::memcpy(test, gold_even, elem_size);

    auto start = std::chrono::steady_clock::now();

    reverse_many(test,count);

    auto end = std::chrono::steady_clock::now();
    time += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
                .count();
    const uint64_t record[2]={(uint64_t)i,(uint64_t)count};
    emit(record,sizeof record);emit(test,sizeof test);

    if (count % 2 == 0) {
      error = std::memcmp(test, gold_even, elem_size);
    } else {
      error = std::memcmp(test, gold_odd, elem_size);
    }

    if (error) {
      break;
    }
  }

  std::printf("Total kernel execution time: %f (s)\n", time * 1e-9f);
  std::printf("%s\n", error ? "FAIL" : "PASS");

  if(capture) {
    const bool bad=std::ferror(capture);const int closed=std::fclose(capture);
    if(bad || closed){std::fprintf(stderr,"FAIL capture close\n");return 2;}
  }

  return 0;
}
