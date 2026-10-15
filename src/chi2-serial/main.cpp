#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <climits>
#include <cerrno>
#include <stdexcept>
#include <new>
#include "chi2.hpp"

#include "reference.h"

static int number(const char* s) {
  errno=0;char* end=nullptr;long v=strtol(s,&end,10);
  if(errno||end==s||*end||v<0||v>INT_MAX)throw std::runtime_error("invalid integer argument");
  return int(v);
}
struct Buffers {unsigned char* data=nullptr;float *out=nullptr,*ref=nullptr;~Buffers(){free(data);free(out);free(ref);}};

static int run(int argc, char *argv[]) {
  if (argc != 7) {
    std::printf("Usage: %s <rows> <cols> <cases> <controls> <threads> <repeat>\n",
                argv[0]);
    return 1;
  }

  unsigned int rows=number(argv[1]),cols=number(argv[2]);
  int ncases=number(argv[3]),ncontrols=number(argv[4]);
  int nthreads=number(argv[5]),repeat=number(argv[6]);
  if(!rows||!cols||!nthreads||!repeat||uint64_t(ncases)+ncontrols>rows||
     uint64_t(ncases)+ncontrols+8>INT_MAX||uint64_t(rows)*cols>SIZE_MAX)
    throw std::runtime_error("invalid dimensions/groups/work or source integer overflow");

  std::printf("Individuals=%u SNPs=%u cases=%d controls=%d nthreads=%d\n",
              rows, cols, ncases, ncontrols, nthreads);

  size_t size = (size_t)rows * cols;
  std::printf("Size of the data = %lu\n", (unsigned long)size);

  unsigned char *dataT = (unsigned char *)std::malloc(size);
  float *results = (float *)std::malloc(cols * sizeof(float));
  float *cpu_results = (float *)std::malloc(cols * sizeof(float));
  Buffers memory;memory.data=dataT;memory.out=results;memory.ref=cpu_results;
  if (dataT == NULL || results == NULL || cpu_results == NULL) {
    std::printf("ERROR: Memory for data not allocated.\n");
    return 1;
  }

  std::mt19937 gen(19937);
  std::uniform_int_distribution<> distrib(0, 2);
  for (size_t i = 0; i < size; i++) {
    dataT[i] = (unsigned char)(distrib(gen) + '0');
  }

  Config config={rows,cols,uint32_t(ncases),uint32_t(ncontrols),uint32_t(nthreads),uint32_t(repeat)};
  ColumnState* states=capture_begin(config,dataT);work=Work{};
  auto start = std::chrono::high_resolution_clock::now();
  for (int r = 0; r < repeat; r++) {
    chi2_kernel(rows,cols,ncases,ncontrols,nthreads,dataT,results,states);
    capture_call(results,r);
  }
  auto end = std::chrono::high_resolution_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count()-observer_ns;
  std::printf("Average kernel execution time = %f (s)\n", time * 1e-9f / repeat);

  start = std::chrono::high_resolution_clock::now();
  cpu_kernel(rows, cols, ncases, ncontrols, dataT, cpu_results);
  end = std::chrono::high_resolution_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Host execution time = %f (s)\n", time * 1e-9f);

  int error=!native_verify(cpu_results,results,cols);
  capture_end(cpu_results,error);
  std::printf("%s\n", error ? "FAIL" : "PASS");

  return error ? 1 : 0;
}
int main(int argc,char**argv){try{return run(argc,argv);}catch(const std::exception& e){fprintf(stderr,"Chi2 error: %s\n",e.what());return 2;}}
