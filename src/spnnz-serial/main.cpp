#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>
#include "utils.h"

// Scalar semantic equivalent of opaque cusparseSnnz(COLUMN), not a
// reconstruction of vendor kernel policies. Keep every physical invocation
// opaque to interprocedural loop-invariant hoisting on the supported GCC build.
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((noinline, noipa))
#endif
int count_nnz_columns(const float *dense, int64_t m, int64_t n, int64_t lda,
                      std::vector<int> &counts)
{
  int total = 0;
  for (int64_t column = 0; column < n; ++column) {
    int count = 0;
    for (int64_t row = 0; row < m; ++row)
      if (dense[row + column * lda] != 0.0f) ++count;
    counts[column] = count;
    total += count;
  }
  return total;
}

static void write_actual(FILE *f, const void *data, size_t bytes)
{
  if (f && fwrite(data, 1, bytes, f) != bytes) {
    perror("SPNNZ capture write"); std::exit(2);
  }
}

static FILE *capture_input(const float *dense, int64_t m, int64_t n,
                           int64_t requested, int repeat)
{
  const char *path = getenv("SPNNZ_CAPTURE");
  std::string generated_path;
  if (!path) if (const char *dir = getenv("SPNNZ_CAPTURE_DIR")) {
    generated_path=std::string(dir)+"/"+std::to_string(m)+"_"+std::to_string(n)+
      "_"+std::to_string(requested)+"_"+std::to_string(repeat)+".bin";
    path=generated_path.c_str();
  }
  if (!path) return nullptr;
  FILE *f = fopen(path, "wbx");
  if (!f) { perror("SPNNZ capture exclusive open"); std::exit(2); }
  const uint64_t header[] = {0x53504e4e5a303031ULL, (uint64_t)m, (uint64_t)n,
                            (uint64_t)requested, (uint64_t)repeat};
  write_actual(f, header, sizeof(header));
  uint64_t stored = 0;
  // Lossless representation of EVERY actual cell. Only observed all-zero
  // FP32 bits may be implicit; every other bit pattern is recorded verbatim.
  for (uint64_t index = 0; index < (uint64_t)(m*n); ++index) {
    uint32_t bits; memcpy(&bits, dense+index, sizeof(bits));
    if (bits != 0) {
      write_actual(f, &index, sizeof(index));
      write_actual(f, &bits, sizeof(bits)); ++stored;
    }
  }
  uint64_t sentinel = (uint64_t)(m*n);
  write_actual(f, &sentinel, sizeof(sentinel));
  write_actual(f, &stored, sizeof(stored));
  return f;
}

int main(int argc, char *argv[])
{
  if (argc != 5) {
    printf("This function computes the number of nonzero elements per row or column");
    printf(" and the total number of nonzero elements in a dense matrix.\n");
    printf("Usage %s <M> <N> <nnz> <repeat>\n", argv[0]);
    printf("nnz is the number of non-zero elements\n"); return 1;
  }
  int64_t m = atol(argv[1]), n = atol(argv[2]), h_nnz = atol(argv[3]);
  int repeat = atoi(argv[4]);
  // Original lda=n, m-sized output and m*n allocation have a valid combined
  // contract only for square inputs. Do not invent rectangular CUDA behavior.
  if (m <= 0 || n <= 0 || m != n || m > std::numeric_limits<int>::max() ||
      m > std::numeric_limits<int64_t>::max()/n ||
      m*n > std::numeric_limits<int>::max() ||
      (uint64_t)(m*n) > std::numeric_limits<size_t>::max()/sizeof(float) ||
      h_nnz < 0 || h_nnz > m*n || repeat < 1) {
    printf("Invalid arguments (source allocation requires a square matrix and int counts)\n");
    return 1;
  }
  const int64_t num_rows=m, num_cols=n, lda=num_cols, dense_size=m*n;
  std::vector<float> h_dense(dense_size);
  printf("Initializing host matrices..\n");
  init_matrix(h_dense.data(), num_rows, num_cols, h_nnz);
  FILE *capture = capture_input(h_dense.data(),m,n,h_nnz,repeat);
  std::vector<int> nnzPerRowColumn(num_rows);
  int nnzTotal=0;
  std::chrono::nanoseconds elapsed(0);
  auto overall_start=std::chrono::steady_clock::now();
  for(int i=0;i<repeat;++i) {
    auto start=capture?std::chrono::steady_clock::now():overall_start;
    nnzTotal=count_nnz_columns(h_dense.data(),num_rows,num_cols,lda,nnzPerRowColumn);
    if(capture) elapsed+=std::chrono::steady_clock::now()-start;
    write_actual(capture,&nnzTotal,sizeof(nnzTotal));
    write_actual(capture,nnzPerRowColumn.data(),nnzPerRowColumn.size()*sizeof(int));
  }
  if(!capture) elapsed=std::chrono::steady_clock::now()-overall_start;
  printf("Average execution time of cusparseSnnz : %f (us)\n",
         (elapsed.count()*1e-3f)/repeat);
  int correct=1;
  if(h_nnz!=nnzTotal) {
    printf("nnz: %d != %d\n",(int)h_nnz,nnzTotal);
    correct=0;
  } else {
    // Original native validation, including its row labels/addressing.
    for(int64_t i=0;i<num_rows;++i) {
      int nnz=0;
      for(int64_t j=0;j<num_cols;++j)
        if(h_dense[i*num_cols+j]!=0) ++nnz;
      if(nnz!=nnzPerRowColumn[i]) {
        printf("@row %ld %d != %d\n",i,nnz,nnzPerRowColumn[i]);
        correct=0; break;
      }
    }
  }
  if(correct) printf("sparse_nnz_example test PASSED\n");
  else printf("sparse_nnz_example test FAILED: wrong result\n");
  write_actual(capture,&correct,sizeof(correct));
  if(capture && fclose(capture)) {perror("SPNNZ capture close");return 2;}
  return EXIT_SUCCESS; // Preserve original stdout-only native failure contract.
}
