#include "header.h"

int main(int argc, char* argv[])
{
  bool iidchk = 0;
  uint32_t samplesize = 1;
  uint32_t len = NUMBER_OF_SAMPLES;
  uint32_t numparallel = PARALLELISM;
  uint32_t numblock = BLOCK;
  uint32_t numthread = THREAD;
  bool verbose = VERBOSE;
  uint8_t *data;

  if (argc < 2) {
    fprintf(stderr, "Usage: %s input-file\n", argv[0]);
    return 1;
  }
  const char *in_file_name = argv[1];
#ifndef PERMUTATE_DATA_PATH
#define PERMUTATE_DATA_PATH ".data/test_data/truerand_1bit.bin"
#endif
  // Preserve the original Make argv without writing into the CUDA directory.
  // Resolve ONLY its missing canonical dataset to our authentic DVC-owned copy.
  if (strcmp(in_file_name, "../permutate-cuda/test_data/truerand_1bit.bin") == 0) {
    FILE *original = fopen(in_file_name, "rb");
    if (original) fclose(original);
    else in_file_name = PERMUTATE_DATA_PATH;
  }

  /* set the parameter and read the data from the input file */
  int status = input_by_user(&samplesize, &len, &numparallel, &numblock, &numthread, &verbose, in_file_name);
  if (status == 1) {
    return 1;
  }

  data = (uint8_t*)calloc(len, sizeof(uint8_t));
  if (data == NULL) {
     printf("Fail to allocate a data array\n");
     return 1;
  }
  if (read_data_from_file(data, samplesize, len, in_file_name) != 0) {
    free(data);
    return 1;
  }

  /* permutation testing */
  try {
    iidchk = permutation_testing(data, samplesize, len, numparallel, numblock, numthread, verbose);
  } catch (const std::bad_alloc &) {
    fprintf(stderr, "Permutation allocation failed\n");
    free(data);
    return 1;
  }

  /* print the result of the permutation testing. */
  if (iidchk)
    printf("==> Assume that the noise source outputs are IID! \n");
  else
    printf("==> Reject the IID assumption! \n");

  free(data);

  return 0;
}
