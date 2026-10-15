#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <chrono>
#include <cerrno>
#include <climits>
#include "util.h"
#include "image.h"
#include "kernel.h"

int main(int argc, char* argv[]) 
{
  if (argc != 4) {
    printf("Usage: %s <width> <height> <repeat>\n", argv[0]);
    return 1;
  }

  long values[3];
  for (int i = 0; i < 3; ++i) {
    char *end;
    errno = 0;
    values[i] = strtol(argv[i + 1], &end, 10);
    if (errno || !argv[i + 1][0] || *end || values[i] <= 0 || values[i] > INT_MAX) {
      fprintf(stderr, "Arguments must be positive integers no larger than INT_MAX.\n");
      return 1;
    }
  }
  const int width = values[0];
  const int height = values[1];
  const int repeat = values[2];
  if (width < 3 || height < 3 || (size_t)width * height > INT_MAX / 4) {
    fprintf(stderr, "Dimensions must be at least three, with at most INT_MAX/4 pixels.\n");
    return 1;
  }

  const int input_image_pitch = width;
  const int output_image_pitch = width * 4;
  const int numPix = width * height;
  const int input_image_size = numPix * sizeof(uchar);
  const int output_image_size = numPix * 4 * sizeof(uchar);

  uchar *input = (uchar*) malloc (input_image_size);
  uchar *output = (uchar*) malloc (output_image_size);
  if (!input || !output) {
    fprintf(stderr, "Host allocation failed.\n");
    free(input); free(output);
    return 1;
  }

  // RGGB, GRBG, GBRG, BGGR
  const int bayer_pattern = RGGB;

  // input image with random values
  srand(123);
  for (int i = 0; i < numPix; i++) {
    input[i] = rand() % 256;
  }

  const uint teamX = (width + tile_cols - 1) / tile_cols;
  const uint teamY = (height + tile_rows - 1) / tile_rows;

  {
    auto start = std::chrono::steady_clock::now();

    //this version takes a tile (z=1) and each tile job does 4 line median sorts
    for (int i = 0; i < repeat; i++) {
      memset(output, 0, output_image_size);
      malvar_he_cutler_demosaic (
        teamX, teamY,
        height, width, 
        input, input_image_pitch,
        output, output_image_pitch,
        bayer_pattern );
    }

    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    printf("Average kernel execution time %f (s)\n", time * 1e-9f / repeat);
  }

  long sum = 0;
  for (int i = 0; i < numPix; i++) sum += output[i];
  printf("Checksum: %ld\n", sum);

  // Optional validation capture is outside the original timed region.
  const char *capture = getenv("DEBAYER_OUTPUT");
  if (capture) {
    FILE *file = fopen(capture, "wb");
    bool ok = file && fwrite(output, 1, output_image_size, file) == (size_t)output_image_size;
    if (file && fclose(file) != 0) ok = false;
    if (!ok) {
      fprintf(stderr, "Output capture failed.\n");
      free(input); free(output);
      return 1;
    }
  }

  free(input);
  free(output);
  return 0;
}
