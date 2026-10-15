#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <chrono>
#include <vector>
#include "kernel.h"
#include "reference.h"
#include "state_io.h"
#include <cerrno>
#include <climits>
#include <cinttypes>

// Example
// https://pytorch.org/docs/stable/generated/torch.flip.html

// display the values of a property in a tensor
void property (const char* name, std::vector<int64_t> p)
{
  printf("%s: ( ", name);
  for (uint64_t i = 0; i < p.size(); i++) {
    printf("%" PRId64 " ", p[i]);
  }
  printf(")\n");
}

template <typename scalar_t>
int flip (const int64_t num_dims, const int64_t num_flip_dims,
           const int32_t dim_size, const int32_t repeat)
{
  std::vector<int64_t> flip;
  std::vector<int64_t> shape;
  std::vector<int64_t> stride;

  for (int64_t i = 0; i < num_dims; i++) {
#ifdef EXAMPLE
    shape.push_back(2);
#else
    shape.push_back(dim_size);
#endif
  }

  int64_t n = 1;
  for (int64_t i = 0; i < num_dims; i++) {
    n = n * shape[i];
  }

  for (int64_t i = 0; i < num_flip_dims; i++) {
    flip.push_back(i);
  }

  stride.push_back(shape[1] * shape[2]);
  stride.push_back(shape[2]);
  stride.push_back(1);

  property("shape", shape);
  property("flip_dims", flip);
  property("stride", stride);

  int64_t input_size_bytes = n * sizeof(scalar_t);
  int64_t output_size_bytes = input_size_bytes;

  scalar_t *input = (scalar_t*) malloc (input_size_bytes);

  if (!input) { fprintf(stderr,"Flip allocation failed\n"); return 1; }
  for (int i = 0; i < n; i++) {
    input[i] = (scalar_t) i;
  }

  scalar_t *output = (scalar_t*) malloc(output_size_bytes);
  scalar_t *output_ref = (scalar_t*) malloc(output_size_bytes);
  if (!output || !output_ref) {
    fprintf(stderr,"Flip allocation failed\n");free(input);free(output);free(output_ref);return 1;
  }
  int status=0;

  scalar_t *d_input = input; 
  scalar_t *d_output = output; 
  int64_t *d_shape = shape.data();
  int64_t *d_flip_dims = flip.data();
  int64_t *d_strides = stride.data();
  int64_t *d_strides_contiguous = stride.data();

  if (!flip_state(input,n,sizeof(scalar_t),num_dims,shape[0],num_flip_dims,repeat,0)) { status=1;goto cleanup; }
  {
    // warmup and verify
    flip_kernel<scalar_t>(
      d_input, d_output, n, d_flip_dims, num_flip_dims,
      d_strides, d_strides_contiguous, d_shape, num_dims);

    flip_kernel_cpu<scalar_t>(
      input, output_ref, n, flip.data(), num_flip_dims,
      stride.data(), stride.data(), shape.data(), num_dims);

    int error = memcmp(output, output_ref, output_size_bytes);
    printf("%s\n", error ? "FAIL" : "PASS");
    if (error) status=1;

    #ifdef EXAMPLE
      for (int i = 0; i < n; i++) {
        printf("%f ", output[i]);
      }
      printf("\n");
    #endif

    auto start = std::chrono::steady_clock::now();

    for (int i = 0; i < repeat; i++) {
      flip_kernel<scalar_t>(
        d_input,
        d_output,
        n,
        d_flip_dims,
        num_flip_dims,
        d_strides,
        d_strides_contiguous,
        d_shape,
        num_dims);
    }

    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    printf("Average execution time of the flip kernel: %f (ms)\n", (time * 1e-6f) / repeat);
    if (!flip_state(output,n,sizeof(scalar_t),num_dims,shape[0],num_flip_dims,repeat,1)) { status=1;goto cleanup; }
  }

cleanup:
  free(input);
  free(output);
  free(output_ref);
  return status;
}

int main(int argc, char* argv[])
{
  if (argc != 4) {
    printf("Usage: %s <number of dimensions> <size of each dimension> <repeat>\n", argv[0]);
    return 1;
  }

  setvbuf(stdout,nullptr,_IOLBF,0);
  int args[3];
  for (int k=0;k<3;++k) {
    char* tail=nullptr;errno=0;long value=strtol(argv[k+1],&tail,10);
    if(errno || tail==argv[k+1] || *tail || value<=0 || value>INT_MAX ||
       argv[k+1][0]<'0' || argv[k+1][0]>'9') {
      fprintf(stderr,"Invalid dimensions, size or repeat\n");return 1;
    }
    args[k]=int(value);
  }
  if(args[0]!=3 || args[1]>1290) {
    fprintf(stderr,"Source driver requires3 dimensions and size<=1290 (int initialization bound)\n");return 1;
  }
  const int64_t num_dims=args[0],dim_size=args[1];
  const int32_t repeat=args[2];

#ifdef EXAMPLE
  const int64_t num_flip_dims = 2;
#else
  const int64_t num_flip_dims = num_dims;
#endif

  printf("=========== Data type is FP32 ==========\n");
  if (flip<float>(num_dims, num_flip_dims, dim_size, repeat)) return 1;

  printf("=========== Data type is FP64 ==========\n");
  if (flip<double>(num_dims, num_flip_dims, dim_size, repeat)) return 1;

  return 0;
}
