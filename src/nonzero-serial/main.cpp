#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include <cerrno>
#include <climits>
#include "capture.h"

#define MAX_DIMS 2

// Original source templates, with only accelerator qualifiers/indexing removed.
template<typename index_t>
struct TensorDims {
  index_t sizes[MAX_DIMS];
};

template <typename index_t>
void write_indices(int64_t* inp, TensorDims<index_t> dims, int ndim, index_t nzero)
{
  const int64_t nblocks=(nzero+255)/256;
  for(int64_t block=0;block<nblocks;++block) {
    for(int64_t lane=0;lane<256;++lane) {
      auto index = lane + block * 256;
      if (index < nzero) {
        index_t div = 1;
        int64_t idx_flat = inp[index];
        for (int dim = MAX_DIMS; dim >= 0; dim--) {
          if (dim > ndim - 1) continue;
          auto dim_size = dims.sizes[dim];
          inp[index + dim * nzero] = (idx_flat / div) % dim_size;
          div *= dim_size;
        }
      }
    }
  }
}

template <typename T>
struct NonZero
{
  bool operator()(const T &a) const { return a != (T)0; }
};

template <typename scalar_t>
bool nonzero(int nrows, int ncols, int repeat)
{
  const int in_ndims = MAX_DIMS;
  const int64_t in_sizes[MAX_DIMS] = {nrows, ncols};
  const int64_t num_items = in_sizes[0] * in_sizes[1];

  std::mt19937 gen(19937);
  std::uniform_int_distribution<> dist(-1, 1);
  std::vector<scalar_t> input(num_items);

  bool ok = true;
  long long sum_time = 0;
  long long idx_time = 0;

  for (int n = 0; n < repeat; n++) {
    int64_t expected_nzeros = 0;

    do {
      expected_nzeros = 0;
      for (int64_t i = 0; i < num_items; i++) {
        input[i] = static_cast<scalar_t>(dist(gen));
        if (input[i] != static_cast<scalar_t>(0)) {
          expected_nzeros++;
        }
      }
    } while (expected_nzeros == 0);

    capture.input(n,input.data());
    auto sum_start = std::chrono::steady_clock::now();
    NonZero<scalar_t> conversion_op;
    int64_t observed_nzeros = 0;
    for (int64_t i = 0; i < num_items; i++) {
      if (conversion_op(input[i])) {
        observed_nzeros++;
      }
    }
    auto sum_end = std::chrono::steady_clock::now();
    sum_time += std::chrono::duration_cast<std::chrono::nanoseconds>(sum_end - sum_start).count();
    capture.count(n,observed_nzeros,expected_nzeros);

    if (observed_nzeros != expected_nzeros) {
      std::printf("Number of non-zero elements mismatch: %ld != %ld (expected)\n",
                  static_cast<long>(observed_nzeros), static_cast<long>(expected_nzeros));
      ok = false;
    } else {
      std::vector<int64_t> out(observed_nzeros * in_ndims);

      auto idx_start = std::chrono::steady_clock::now();
      int64_t out_index = 0;
      for (int64_t flat = 0; flat < num_items; flat++) {
        if (conversion_op(input[flat])) out[out_index++] = flat;
      }
      auto select_end = std::chrono::steady_clock::now();
      idx_time += std::chrono::duration_cast<std::chrono::nanoseconds>(select_end - idx_start).count();
      // Observe the real stable selected-flat stage before it is overwritten.
      capture.flat(n,out.data(),out_index,observed_nzeros);
      auto write_start = std::chrono::steady_clock::now();
      TensorDims<int64_t> out_dims;
      for(int dim=0;dim<in_ndims;++dim) out_dims.sizes[dim]=in_sizes[dim];
      write_indices<int64_t>(out.data(),out_dims,in_ndims,observed_nzeros);
      auto idx_end = std::chrono::steady_clock::now();
      idx_time += std::chrono::duration_cast<std::chrono::nanoseconds>(idx_end - write_start).count();
      capture.coordinates(n,out.data(),observed_nzeros);

      int64_t count_verified = 0;
      for (int64_t i = 0; i < observed_nzeros; i++) {
        if (in_ndims == 1) {
          if (input[out[i]] != static_cast<scalar_t>(0)) {
            count_verified++;
          }
        }
        if (in_ndims == 2) {
          const int64_t row = out[i];
          const int64_t col = out[observed_nzeros + i];
          if (input[in_sizes[1] * row + col] != static_cast<scalar_t>(0)) {
            count_verified++;
          }
        }
      }

      ok = count_verified == observed_nzeros;
    }

    if (!ok) {
      break;
    }
  }

  std::printf("Average time for sum reduction: %lf (us)\n",
              static_cast<double>(sum_time) * 1e-3 / repeat);
  std::printf("Average time for write index operations: %lf (us)\n",
              static_cast<double>(idx_time) * 1e-3 / repeat);
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  return ok;
}

static bool parse_integer(const char* text,int& result)
{
  if(!*text) return false;
  const char* digits=text;
  if(*digits=='-') ++digits;
  if(!*digits) return false;
  for(const char* p=digits;*p;++p) if(*p<'0' || *p>'9') return false;
  errno=0;
  char* end;
  long value=std::strtol(text,&end,10);
  if(errno || *end || value<INT_MIN || value>INT_MAX) return false;
  result=static_cast<int>(value);
  return true;
}

int main(int argc, char* argv[])
{
  if (argc != 4) {
    std::printf("Usage: %s <number of rows> <number of columns> <repeat>\n", argv[0]);
    return 1;
  }

  int nrows,ncols,repeat;
  if(!parse_integer(argv[1],nrows) || !parse_integer(argv[2],ncols) || !parse_integer(argv[3],repeat)) {
    std::fprintf(stderr,"rows, columns and repeat must be signed decimal int values\n");
    return 1;
  }

  if (nrows <= 0) {
    nrows = 1;
  }
  if (ncols <= 0) {
    ncols = 1;
  }
  if (repeat <= 0) {
    repeat = 1;
  }
  if(int64_t(nrows)*ncols>INT_MAX) {
    std::fprintf(stderr,"shape exceeds original signed-int input-loop range\n"); return 1;
  }
  capture.start(nrows,ncols,repeat);
  bool all_ok=true;

  for (int w = 0; w < 2; w++) {
    std::printf("=========== Data type is I8 ==========\n");
    capture.begin(w,0);
    all_ok=nonzero<int8_t>(nrows, ncols, repeat) && all_ok;

    std::printf("=========== Data type is I16 ==========\n");
    capture.begin(w,1);
    all_ok=nonzero<int16_t>(nrows, ncols, repeat) && all_ok;

    std::printf("=========== Data type is I32 ==========\n");
    capture.begin(w,2);
    all_ok=nonzero<int32_t>(nrows, ncols, repeat) && all_ok;

    std::printf("=========== Data type is FP32 ==========\n");
    capture.begin(w,3);
    all_ok=nonzero<float>(nrows, ncols, repeat) && all_ok;

    std::printf("=========== Data type is FP64 ==========\n");
    capture.begin(w,4);
    all_ok=nonzero<double>(nrows, ncols, repeat) && all_ok;
  }

  capture.finish();
  return all_ok ? 0 : 1;
}
