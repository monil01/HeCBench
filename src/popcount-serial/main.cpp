#include <stdio.h>
#include <stdlib.h>
#include <chrono>
#include <cerrno>
#include <climits>
#include "kernel.h"
#include "state_io.h"

#define m1  0x5555555555555555
#define m2  0x3333333333333333 
#define m4  0x0f0f0f0f0f0f0f0f 
#define h01 0x0101010101010101

#define BLOCK_SIZE 256

// reference implementation
int popcount_ref(unsigned long x)
{
  int count;
  for (count=0; x; count++)
    x &= x - 1;
  return count;
}

bool checkResults(const unsigned long *d, const int *r, const int length)
{
  int error = 0;
  for (int i=0;i<length;i++)
    if (popcount_ref(d[i]) != r[i]) {
      error = 1;
      break;
    }

  if (error)
    printf("Fail\n");
  else
    printf("Success\n");
  return error == 0;
}

int main(int argc, char* argv[])
{
  if (argc != 3) {
    printf("Usage: %s <length> <repeat>\n", argv[0]);
    return 1;
  }
  setvbuf(stdout,nullptr,_IOLBF,0);
  int args[2];
  for (int k=0;k<2;++k) {
    errno=0;char* end=nullptr;long v=strtol(argv[k+1],&end,10);
    if (errno || end==argv[k+1] || *end || v<=0 || v>INT_MAX ||
        argv[k+1][0]<'0' || argv[k+1][0]>'9') {
      fprintf(stderr,"Invalid length or repeat\n");return 1;
    }
    args[k]=int(v);
  }
  const int length=args[0],repeat=args[1];
  int status=0;

  unsigned long *data = NULL;
  int *result = NULL;
  int s1 = posix_memalign((void**)&data, 1024, length*sizeof(unsigned long));
  int s2 = posix_memalign((void**)&result, 1024, length*sizeof(int));
  if (s1 != 0 || s2 != 0) {
    printf("Error: posix_memalign fails\n");
    if (s1 == 0) free(data);
    if (s2 == 0) free(result);
    return 1;
  }

  // initialize input
  srand(2);
  for (int i = 0; i < length; i++) {
    unsigned long t = (unsigned long)rand() << 32;
    data[i] = t | rand();
  }

  if (!popcount_state(data,nullptr,length,repeat,0)) { free(data);free(result);return 1; }
{
  auto start = std::chrono::steady_clock::now();
  for (int n = 0; n < repeat; n++) {
    pc1(data, result, length);
  }
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average kernel execution time (pc1): %f (us)\n", (time * 1e-3) / repeat);

  if (!checkResults(data, result, length)) status=1;
  if (!popcount_state(data,result,length,repeat,1)) { status=1; goto cleanup; }
  //========================================================================================

  start = std::chrono::steady_clock::now();
  for (int n = 0; n < repeat; n++) {
    pc2(data, result, length);
  }
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average kernel execution time (pc2): %f (us)\n", (time * 1e-3) / repeat);

  if (!checkResults(data, result, length)) status=1;
  if (!popcount_state(data,result,length,repeat,2)) { status=1; goto cleanup; }
  //========================================================================================

  start = std::chrono::steady_clock::now();
  for (int n = 0; n < repeat; n++) {
    pc3(data, result, length);
  }
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average kernel execution time (pc3): %f (us)\n", (time * 1e-3) / repeat);

  if (!checkResults(data, result, length)) status=1;
  if (!popcount_state(data,result,length,repeat,3)) { status=1; goto cleanup; }
  //========================================================================================

  start = std::chrono::steady_clock::now();
  for (int n = 0; n < repeat; n++) {
    pc4(data, result, length);
  }
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average kernel execution time (pc4): %f (us)\n", (time * 1e-3) / repeat);

  if (!checkResults(data, result, length)) status=1;
  if (!popcount_state(data,result,length,repeat,4)) { status=1; goto cleanup; }
  //========================================================================================

  start = std::chrono::steady_clock::now();
  for (int n = 0; n < repeat; n++) {
    pc5(data, result, length);
  }
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average kernel execution time (pc5): %f (us)\n", (time * 1e-3) / repeat);

  if (!checkResults(data, result, length)) status=1;
  if (!popcount_state(data,result,length,repeat,5)) { status=1; goto cleanup; }
  //========================================================================================

  start = std::chrono::steady_clock::now();
  for (int n = 0; n < repeat; n++) {
    pc6(data, result, length);
  }
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average kernel execution time (pc6): %f (us)\n", (time * 1e-3) / repeat);

  if (!checkResults(data, result, length)) status=1;
  if (!popcount_state(data,result,length,repeat,6)) { status=1; goto cleanup; }
}

cleanup:
  free(data);
  free(result);
  return status;
}
