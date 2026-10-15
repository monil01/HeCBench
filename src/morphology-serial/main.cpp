#include "morphology.h"
#include <cerrno>
#include <climits>
#include <cstdint>

void display(unsigned char *img, const int height, const int width)
{
  for (int i = 0; i < height; i++) {
    for (int j = 0; j < width; j++)
      printf("%d ", img[i*width+j]);
    printf("\n");
  }
  printf("\n");
}

int main(int argc, char* argv[])
{
  if (argc != 6) {
    printf("Usage: %s <kernel width> <kernel height> ", argv[0]);
    printf("<image width> <image height> <repeat>\n");
    return 1;
  }

  int values[5];
  for (int i = 0; i < 5; ++i) {
    char *end = nullptr;
    errno = 0;
    long value = strtol(argv[i + 1], &end, 10);
    if (errno || end == argv[i + 1] || *end || value <= 0 || value > INT_MAX) {
      fprintf(stderr, "arguments must be positive ints\n");
      return 1;
    }
    values[i] = (int)value;
  }
  int hsize = values[0];
  int vsize = values[1];
  int width = values[2];
  int height = values[3];
  int repeat = values[4];
  if (hsize > 64 || vsize > 64 || int64_t(width) * height > INT_MAX - 128) {
    fprintf(stderr, "kernel sizes must be <=64 and image indexing must fit int\n");
    return 1;
  }

  unsigned int memSize = width * height * sizeof(unsigned char);

  unsigned char* srcImg = (unsigned char*) malloc (memSize);
  unsigned char* tmpImg = (unsigned char*) malloc (memSize);
  if (!srcImg || !tmpImg) {
    fprintf(stderr, "allocation failed\n");
    free(srcImg); free(tmpImg);
    return 1;
  }

  for (int i = 0; i < height; i++) 
    for (int j = 0; j < width; j++)
      srcImg[i*width+j] = (i == (height/2 - 1) && 
                           j == (width/2 - 1)) ? WHITE : BLACK;

  {
    double dilate_time = 0.0, erode_time = 0.0;

    for (int n = 0; n < repeat; n++) {
      dilate_time += dilate(srcImg, tmpImg, width, height, hsize, vsize);
      erode_time += erode(srcImg, tmpImg, width, height, hsize, vsize);
    }

    printf("Average kernel execution time (dilate): %f (s)\n", (dilate_time * 1e-9f) / repeat);
    printf("Average kernel execution time (erode): %f (s)\n", (erode_time * 1e-9f) / repeat);
  }

  uint64_t s = 0;
  for (unsigned int i = 0; i < memSize; i++) s += srcImg[i];
  printf("%s\n", s == WHITE ? "PASS" : "FAIL");

  free(srcImg);
  free(tmpImg);
  return s == WHITE ? 0 : 1;
}
