/* Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 *  * Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 *  * Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *  * Neither the name of NVIDIA CORPORATION nor the names of its
 *    contributors may be used to endorse or promote products derived
 *    from this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
 * EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
 * PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
 * CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
 * EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
 * PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
 * PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
 * OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <vector>

#ifndef N
#define N 48
#endif
#ifndef BATCH_SIZE
#define BATCH_SIZE 10000
#endif
#ifdef DOUBLE_PRECISION
using DATA_TYPE = double;
#define MAX_ERROR 1e-15
#else
using DATA_TYPE = float;
#define MAX_ERROR 1e-6
#endif
static_assert(N > 0 && BATCH_SIZE > 0, "Positive matrix and batch sizes required");

static void initRandomMatrix(DATA_TYPE* matrix)
{
  for (int i = 0; i < N; ++i)
    for (int j = 0; j < N; ++j)
      matrix[size_t(j)*N+i] = DATA_TYPE(1.) + DATA_TYPE(std::rand())/DATA_TYPE(RAND_MAX);
  for (int i = 0; i < N; ++i) matrix[size_t(i)*N+i] += DATA_TYPE(N);
}

// In-place left-looking (Crout) LU with partial pivoting. Compensated dot
// summation uses only DATA_TYPE operations and preserves float/double storage.
// Pivots are LAPACK/cuBLAS base-1. info is the first exactly zero U pivot.
static int factor(DATA_TYPE* a, int n, int* pivots)
{
  int info = 0;
  for (int k = 0; k < n; ++k) {
    // Remaining columns contain original entries with prior row swaps applied.
    // Compute U above the diagonal and the prospective L column below it.
    for (int i = 0; i < n; ++i) {
      DATA_TYPE sum = 0, correction = 0;
      for (int inner = 0; inner < std::min(i,k); ++inner) {
        const DATA_TYPE product = a[size_t(inner)*n+i]*a[size_t(k)*n+inner];
        const DATA_TYPE adjusted = product-correction;
        const DATA_TYPE next = sum+adjusted;
        correction = (next-sum)-adjusted;
        sum = next;
      }
      a[size_t(k)*n+i] -= sum;
    }
    int pivot = k;
    DATA_TYPE maximum = std::fabs(a[size_t(k)*n+k]);
    for (int i = k+1; i < n; ++i) {
      const DATA_TYPE value = std::fabs(a[size_t(k)*n+i]);
      if (value > maximum) { maximum = value; pivot = i; }
    }
    pivots[k] = pivot+1;
    if (pivot != k)
      for (int j = 0; j < n; ++j) std::swap(a[size_t(j)*n+k],a[size_t(j)*n+pivot]);
    const DATA_TYPE diagonal = a[size_t(k)*n+k];
    if (diagonal == DATA_TYPE(0)) {
      if (info == 0) info = k+1;
      continue;
    }
    for (int i = k+1; i < n; ++i) a[size_t(k)*n+i] /= diagonal;
  }
  return info;
}

static void factorBatch(DATA_TYPE* matrices, int* pivots, int* info)
{
  for (int batch = 0; batch < BATCH_SIZE; ++batch)
    info[batch] = factor(matrices+size_t(batch)*N*N,N,pivots+size_t(batch)*N);
}

static void getLUdecoded(const DATA_TYPE* matrix, DATA_TYPE* lower, DATA_TYPE* upper)
{
  std::fill(lower,lower+N*N,DATA_TYPE(0));
  std::fill(upper,upper+N*N,DATA_TYPE(0));
  for (int i = 0; i < N; ++i) {
    lower[size_t(i)*N+i] = DATA_TYPE(1);
    for (int j = 0; j < i; ++j) lower[size_t(j)*N+i] = matrix[size_t(j)*N+i];
    for (int j = i; j < N; ++j) upper[size_t(j)*N+i] = matrix[size_t(j)*N+i];
  }
}

static void getPmatFromPivot(DATA_TYPE* matrix, const int* pivots)
{
  int permutation[N];
  for (int i = 0; i < N; ++i) permutation[i] = i;
  for (int i = 0; i < N; ++i) std::swap(permutation[i],permutation[pivots[i]-1]);
  std::fill(matrix,matrix+N*N,DATA_TYPE(0));
  for (int i = 0; i < N; ++i) matrix[size_t(permutation[i])*N+i] = DATA_TYPE(1);
}

static void matrixMultiply(DATA_TYPE* result, const DATA_TYPE* a, const DATA_TYPE* b)
{
  std::fill(result,result+N*N,DATA_TYPE(0));
  // Keep the source's i,j,k order and DATA_TYPE product/sum precision.
  for (int i = 0; i < N; ++i)
    for (int j = 0; j < N; ++j)
      for (int k = 0; k < N; ++k)
        result[size_t(j)*N+i] += a[size_t(k)*N+i]*b[size_t(j)*N+k];
}

static bool checkRelativeError(const DATA_TYPE* reference, const DATA_TYPE* actual,
                               DATA_TYPE limit)
{
  DATA_TYPE maximum = 0;
  for (int i = 0; i < N*N; ++i) {
    if (!std::isfinite(reference[i]) || !std::isfinite(actual[i])) return false;
    const DATA_TYPE magnitude = std::fabs(reference[i]);
    const DATA_TYPE error = std::fabs(reference[i]-actual[i]);
    if (magnitude != DATA_TYPE(0) && error > DATA_TYPE(0))
      maximum = std::max(maximum,error/magnitude);
    if (maximum > limit) return false;
  }
  return true;
}

int main(int argc, char** argv)
{
  if (argc != 2) {
    std::printf("Usage: %s <repeat>\n",argv[0]);
    return 1;
  }
  char* end;
  errno = 0;
  const long repeat = std::strtol(argv[1],&end,10);
  if (errno || end == argv[1] || *end || repeat <= 0 || repeat >= INT_MAX) {
    std::fprintf(stderr,"repeat must be a positive integer smaller than INT_MAX\n");
    return 1;
  }
  try {
    std::srand(12345);
    std::printf("> initializing..\n");
#ifdef DOUBLE_PRECISION
    std::printf("> using DOUBLE precision..\n");
#else
    std::printf("> using SINGLE precision..\n");
#endif
    std::printf("> pivot ENABLED..\n");
    const size_t elements = size_t(BATCH_SIZE)*N*N;
    std::vector<DATA_TYPE> input(elements,0), output(elements,0);
    std::vector<int> pivots(size_t(BATCH_SIZE)*N,0), info(BATCH_SIZE,0);
    std::printf("> generating random matrices..\n");
    for (int batch = 0; batch < BATCH_SIZE; ++batch)
      initRandomMatrix(input.data()+size_t(batch)*N*N);
    std::printf("> performing batched LU decomposition..\n");
    std::chrono::nanoseconds elapsed{0};
    for (int iteration = 0; iteration <= repeat; ++iteration) {
      // Source restores input before each call, outside the timed region.
      std::copy(input.begin(),input.end(),output.begin());
      const auto start = std::chrono::steady_clock::now();
      factorBatch(output.data(),pivots.data(),info.data());
      const auto finish = std::chrono::steady_clock::now();
      if (iteration != 0)
        elapsed += std::chrono::duration_cast<std::chrono::nanoseconds>(finish-start);
    }
    std::printf("Average kernel execution time : %f (us)\n",
                double(elapsed.count())*1e-3/double(repeat));
    std::printf("> verifying the result..\n");
    int errors = 0;
    for (int batch = 0; batch < BATCH_SIZE; ++batch) {
      const DATA_TYPE* a = input.data()+size_t(batch)*N*N;
      const DATA_TYPE* lu = output.data()+size_t(batch)*N*N;
      if (info[batch] == 0) {
        DATA_TYPE lower[N*N], upper[N*N], permutation[N*N], pa[N*N], product[N*N];
        getLUdecoded(lu,lower,upper);
        getPmatFromPivot(permutation,pivots.data()+size_t(batch)*N);
        matrixMultiply(pa,permutation,a);
        matrixMultiply(product,lower,upper);
        if (!checkRelativeError(pa,product,DATA_TYPE(MAX_ERROR))) {
          std::printf("> ERROR: accuracy check failed for matrix number %05d..\n",batch+1);
          ++errors;
        }
      } else if (info[batch] > 0) {
        std::printf("> execution for matrix %05d is successful, but U is singular and U(%d,%d) = 0..\n",
                    batch+1,info[batch]-1,info[batch]-1);
      } else {
        std::printf("> ERROR: matrix %05d have an illegal value at index %d = %lf..\n",
                    batch+1,-info[batch],double(a[-info[batch]]));
        ++errors;
      }
    }
    if (errors) {
      std::printf("> TEST FAILED for %d matrices, with precision: %g\n",errors,double(MAX_ERROR));
      return 1;
    }
    std::printf("> TEST SUCCESSFUL, with precision: %g\n",double(MAX_ERROR));
  } catch (const std::exception& error) {
    std::fprintf(stderr,"> ERROR: allocation/runtime failure: %s\n",error.what());
    return 1;
  }
  return 0;
}
