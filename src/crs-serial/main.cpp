//  Created by Liu Chengjian on 17/10/9.
//  Copyright (c) 2017 csliu. All rights reserved.
//

#include "GCRSMatrix.h"
#include "utils.h"
#include <cerrno>
#include <climits>
#include <cstdint>

static_assert(sizeof(long) == 8 && sizeof(unsigned int) == 4,
              "CRS source contract requires 64-bit long packets and 32-bit columns");

static int positive_argument(const char *text) {
  char *end = nullptr;
  errno = 0;
  long value = strtol(text, &end, 10);
  return (!errno && end != text && *end == '\0' && value > 0 && value <= INT_MAX)
         ? (int)value : -1;
}

#include "kernels.cpp"

int main(int argc, const char * argv[]) {

  if (argc != 3) {
    printf("Usage: ./%s workSizePerDataParityBlockInMB numberOfTasks\n", argv[0]);
    exit(0);
  }

  int workSize = positive_argument(argv[1]);
  if (workSize <= 0) {
    printf("Error: Work size must be a positive integer in MB\n");
    return 1;
  }
  size_t bufSize = (size_t)workSize * 1024 * 1024; // workSize per data parity block

  int taskNum = positive_argument(argv[2]);
  if (taskNum <= 0) {
    printf("Error: Number of tasks must be a positive number\n");
    return 1;
  }

  double encode_time = 0.0;

#ifdef DUMP
  for (int m = 4; m <= 4; ++m) {
  for (int n = 8; n <= 8; ++n) {  // w is updated in the nested loop
  for (int k = MAX_K; k <= MAX_K; ++k) {
#else
  for (int m = 1; m <= 4; ++m) {
  for (int n = 4; n <= 8; ++n) {  // w is updated in the nested loop
  for (int k = m; k <= MAX_K; ++k) {
#endif

    int w = gcrs_check_k_m_w(k, m, n);
    if (w < 0) continue;

#ifdef DUMP
    printf("k:%d, m:%d w:%d\n",k,m,w);
#endif

    int *bitmatrix = gcrs_create_bitmatrix(k, m, w);
    if (!bitmatrix) return 1;
    //printMatrix(bitmatrix, k*w, m*w);

    //  adjust the bufSize
    if (bufSize / taskNum == 0) {
      printf("Error: Task count exceeds input bytes per data block\n");
      free(bitmatrix);
      return 1;
    }
    size_t bufSizePerTask = align_value(bufSize / taskNum, sizeof(long) * w);
    if (bufSizePerTask > INT_MAX || bufSizePerTask > SIZE_MAX / taskNum / MAX_K) {
      printf("Error: Work size exceeds source packet/index range\n");
      free(bitmatrix);
      return 1;
    }
    bufSize = bufSizePerTask * taskNum;

    //  compute the bufSize for the last task
    size_t bufSizeForLastTask = bufSize - (bufSizePerTask * (taskNum - 1));
#ifdef DUMP
    printf("Total Size:%zu Size per task:%zu Size for last task:%zu\n",
           bufSize, bufSizePerTask, bufSizeForLastTask);
#endif

    // allocate host buffers
    char* data = (char*) malloc (bufSize * k);
    char* code = (char*) malloc (bufSize * m);
    if (!data || !code) {
      printf("Error: Buffer allocation failed\n");
      free(data); free(code); free(bitmatrix);
      return 1;
    }

    // initialize host buffer
    generateRandomValue(data, bufSize * k);

    size_t dataSizePerAssign = bufSizePerTask * k;
    size_t codeSizePerAssign = bufSizePerTask * m;

    // taskSize will determine the number of kernels to run on a device
    int taskSize = 1;
    int mRemain = m;

    // adjust taskSize
    if (m >= MAX_M) {
      taskSize = m / MAX_M;
      if (m % MAX_M != 0) ++taskSize;
    }

#ifdef DUMP
    printf("task size: %d\n", taskSize);
#endif

    // set up kernel execution parameters
    int *mValue = (int*) malloc (sizeof(int) * taskSize);
    int *index = (int*) malloc (sizeof(int) * taskSize);
    coding_func *coding_function_ptrs = (coding_func*) malloc (sizeof(coding_func) * taskSize);
    if (!mValue || !index || !coding_function_ptrs) {
      free(mValue); free(index); free(coding_function_ptrs);
      free(data); free(code); free(bitmatrix);
      return 1;
    }

    for (int i = 0; i < taskSize; ++i) {
      if (mRemain < MAX_M) {
        mValue[i] = mRemain;
      }else{
        mValue[i] = MAX_M;
        mRemain = mRemain - MAX_M;
      }

      if (i == 0) {
        index[i] = 0;
      }else{
        index[i] = index[i-1] + k * w;
      }
      coding_function_ptrs[i] = coding_func_array[(mValue[i] - 1) * (MAX_W - MIN_W + 1)+ w - MIN_W];
    }

    //  create and then update encoding bit matrix
    unsigned int *all_columns_bitmatrix = (unsigned int*) malloc (sizeof(unsigned int) * k * w * taskSize);
    if (!all_columns_bitmatrix) {
      free(mValue); free(index); free(coding_function_ptrs);
      free(data); free(code); free(bitmatrix);
      return 1;
    }

    int mValueSum = 0;
    for (int i = 0; i < taskSize; ++i) {

      unsigned int *column_bitmatrix = gcrs_create_column_coding_bitmatrix(
          k, mValue[i], w, bitmatrix + k * w * mValueSum * w);
      if (!column_bitmatrix) {
        free(mValue); free(index); free(coding_function_ptrs);
        free(data); free(code); free(bitmatrix); free(all_columns_bitmatrix);
        return 1;
      }

      memcpy((all_columns_bitmatrix + i * k * w), column_bitmatrix, k * w * sizeof(unsigned int));

      free(column_bitmatrix);
      mValueSum += mValue[i];
    }

{
    int warpThreadNum = 32;
    int threadNum = MAX_THREAD_NUM;
    size_t workSizePerWarp = warpThreadNum / w * w;
    size_t workSizePerBlock = threadNum / warpThreadNum * workSizePerWarp * sizeof(size_t);
    size_t blockNum = bufSizePerTask / workSizePerBlock;

    if ((bufSizePerTask % workSizePerBlock) != 0) {
      blockNum = blockNum + 1;
    }

#ifdef DUMP
    printf("#blocks: %zu  blockSize: %d\n", blockNum, threadNum);
#endif

    auto start = std::chrono::steady_clock::now();

    for (int i = 0; i < taskNum; ++i) {
      int count = (i == taskNum-1) ? bufSizeForLastTask : bufSizePerTask;


      int workSizePerGrid = count / sizeof(long);
      int size = workSizePerGrid * sizeof(long);
      mValueSum = 0;
      for (int j = 0; j < taskSize; ++j) {
        coding_function_ptrs[j](k, index[j], 
          (long*)(data + dataSizePerAssign * i), 
          (long*)(code + codeSizePerAssign * i + mValueSum * size),
          all_columns_bitmatrix, 
          threadNum, blockNum, workSizePerGrid);

        mValueSum += mValue[j];
      }
    }
    auto end = std::chrono::steady_clock::now();
    auto etime = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
#ifdef DUMP
    printf("Encoding time over %d tasks: %lf (ms)\n", taskNum, etime * 1e-6);
#endif
    encode_time += etime * 1e-6;
}

#ifdef DUMP
    for (size_t i = 0; i < bufSize*m; i++) printf("%d\n", code[i]);
    printf("\n");
#endif

    free(mValue);
    free(index);
    free(coding_function_ptrs);
    free(bitmatrix);
    free(all_columns_bitmatrix);
    free(code);
    free(data);
  }
  }
  }

  printf("Total encoding time %lf (s)\n", encode_time * 1e-3);

  return 0;
}
