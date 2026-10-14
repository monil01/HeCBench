#include <chrono>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cerrno>
#include <climits>
#include <limits>
#include <new>
#include <vector>
#include "sddmmSerial.hpp"
// Plain CPU initialization and independent source reference; no GPU headers.
#include "../sddmm-batch-cuda/utils.h"

static bool compare_results(const float* values, const float* reference,
                            int batches, int nnz) {
  for (int batch = 0; batch < batches; ++batch) {
    for (int j = 0; j < nnz; ++j) {
      const size_t id = static_cast<size_t>(batch)*nnz+j;
      if (!std::isfinite(values[id]) || !std::isfinite(reference[id]) ||
          fabsf(values[id]-reference[id]) > 1e-2f) {
        printf("@batch%d index%d: %f != %f\n",batch,j,values[id],reference[id]);
        return false;
      }
    }
  }
  return true;
}

int main(int argc, char** argv) {
  if (argc != 8) {
    printf("Single-precision batched dense matrix - dense matrix multiplication into sparse matrix,\n");
    printf("where the sparse matrix is represented in CSR (Compressed Sparse Row) storage format\n");
    printf("Usage %s <number of batches> <M> <K> <N> <number of non-zero elements> <repeat> <verify>\n",argv[0]);
    printf("SDDM (A, B, C) where (A: M * K, B: K * N, C: M * N)\n");
    return 1;
  }
  int args[7];
  for (int i=0; i<7; ++i) {
    char* end=nullptr;
    errno=0;
    const long v=strtol(argv[i+1],&end,10);
    if (errno || end==argv[i+1] || *end || v<0 || v>INT_MAX || (i<6 && v==0)) {
      fprintf(stderr,"invalid dimensions or repeat count\n"); return 1;
    }
    args[i]=static_cast<int>(v);
  }
  const int batches=args[0], rows=args[1], inner=args[2], cols=args[3];
  const int nnz=args[4], repeat=args[5];
  const bool verify=args[6]!=0;
  const size_t a_size=static_cast<size_t>(rows)*inner;
  const size_t b_size=static_cast<size_t>(inner)*cols;
  const size_t c_size=static_cast<size_t>(rows)*cols;
  if (a_size>INT_MAX || b_size>INT_MAX || c_size>INT_MAX || rows==INT_MAX ||
      static_cast<size_t>(nnz)>c_size ||
      static_cast<size_t>(batches)>std::numeric_limits<size_t>::max()/sizeof(float)/
          std::max(a_size,std::max(b_size,c_size))) {
    fprintf(stderr,"invalid matrix sizes or nonzero count\n"); return 1;
  }
  try {
    std::vector<float> a(batches*a_size), b(batches*b_size), dense(batches*c_size);
    std::vector<float> values(static_cast<size_t>(batches)*nnz), reference(values.size());
    std::vector<int> columns(values.size()), offsets(static_cast<size_t>(batches)*(rows+1));
    // Exact original init_matrix calls/order, including every shuffle and draw.
    for (int batch=0; batch<batches; ++batch) {
      init_matrix(a.data()+batch*a_size,rows,inner,static_cast<int>(a_size));
      init_matrix(b.data()+batch*b_size,inner,cols,static_cast<int>(b_size));
      init_matrix(dense.data()+batch*c_size,rows,cols,nnz);
      init_csr(offsets.data()+static_cast<size_t>(batch)*(rows+1),
               values.data()+static_cast<size_t>(batch)*nnz,
               columns.data()+static_cast<size_t>(batch)*nnz,
               dense.data()+batch*c_size,rows,cols,nnz);
    }
    if (verify) {
      printf("Computing the reference SDDMM results (batch size = %d)..\n",batches);
      for (int batch=0; batch<batches; ++batch) {
        // Source helper computes EVERY dense C cell with FP32 products and
        // double sums, then gathers CSR. This is expected-only arithmetic.
        sddmm(a.data()+batch*a_size,b.data()+batch*b_size,dense.data()+batch*c_size,
              reference.data()+static_cast<size_t>(batch)*nnz,
              offsets.data()+static_cast<size_t>(batch)*(rows+1),
              columns.data()+static_cast<size_t>(batch)*nnz,inner,rows,cols);
      }
      printf("Done\n");
    }
    // Source permits optional preprocessing outside the timer. This exact
    // permutation only changes B's CPU layout; every dot still uses every k.
    std::vector<float> bt(b.size());
    prepare_b(batches,inner,cols,b.data(),bt.data());
    std::vector<float>().swap(b);
    const auto start=std::chrono::steady_clock::now();
    for (int iteration=0; iteration<repeat; ++iteration)
      sddmm_serial(batches,rows,inner,cols,nnz,a.data(),bt.data(),
                   offsets.data(),columns.data(),values.data());
    const auto end=std::chrono::steady_clock::now();
    const double micros=std::chrono::duration<double,std::micro>(end-start).count();
    printf("Average execution time of SDDMM: %f (us)\n",micros/repeat);
    if (verify) {
      const bool correct=compare_results(values.data(),reference.data(),batches,nnz);
      puts(correct ? "sddmm_csr_batched_example test PASSED" :
                     "sddmm_csr_batched_example test FAILED: wrong result");
      return correct ? 0 : 1;
    }
    return 0;
  } catch (const std::bad_alloc&) {
    fprintf(stderr,"unable to allocate SDDMM matrices\n"); return 1;
  }
}
