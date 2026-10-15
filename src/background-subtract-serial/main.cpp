#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <chrono>
#include <random>
#include <cerrno>
#include <climits>
#include "kernel.h"
#include "reference.h"
#include "state_io.h"

int main(int argc, char* argv[]) {
  if (argc != 5) {
    printf("Usage: %s <image width> <image height> <merge> <repeat>\n", argv[0]);
    return 1;
  }

  int args[4];
  for (int k = 0; k < 4; ++k) {
    char* tail = nullptr;
    errno = 0;
    long v = strtol(argv[k+1], &tail, 10);
    if (errno || tail == argv[k+1] || *tail || v < 0 || v > INT_MAX ||
        (k != 2 && v == 0) || (k == 2 && v > 1) ||
        argv[k+1][0] < '0' || argv[k+1][0] > '9') {
      fprintf(stderr, "Invalid image dimensions, merge flag or repeat\n"); return 1;
    }
    args[k] = int(v);
  }
  const int width = args[0], height = args[1], merged = args[2], repeat = args[3];
  if (width > INT_MAX / height) { fprintf(stderr, "Image too large\n"); return 1; }

  const int imgSize = width * height;
  const size_t imgSize_bytes = imgSize * sizeof(unsigned char);
  unsigned char *Img = (unsigned char*) malloc (imgSize_bytes);
  unsigned char *Img1 = (unsigned char*) malloc (imgSize_bytes);
  unsigned char *Img2 = (unsigned char*) malloc (imgSize_bytes);
  unsigned char *Bn = (unsigned char*) malloc (imgSize_bytes);
  unsigned char *Bn_ref = (unsigned char*) malloc (imgSize_bytes);
  unsigned char *Mp = (unsigned char*) malloc (imgSize_bytes);
  unsigned char *Tn = (unsigned char*) malloc (imgSize_bytes);
  unsigned char *Tn_ref = (unsigned char*) malloc (imgSize_bytes);

  if (!Img || !Img1 || !Img2 || !Bn || !Bn_ref || !Mp || !Tn || !Tn_ref) {
    fprintf(stderr, "Image allocation failed\n");
    free(Img); free(Img1); free(Img2); free(Bn); free(Bn_ref); free(Mp); free(Tn); free(Tn_ref);
    return 1;
  }
  int status = 0;
  std::mt19937 generator( 123 );
  std::uniform_int_distribution<int> distribute( 0, 255 );

  for (int j = 0; j < imgSize; j++) {
    Bn_ref[j] = Bn[j] = distribute(generator);
    Tn_ref[j] = Tn[j] = 128;
  }

  long time = 0;
  if (!background_initial(width, height, merged, repeat, Bn, Tn)) { status=1; goto cleanup; }

  {
    for (int i = 0; i < repeat; i++) {

      for (int j = 0; j < imgSize; j++) {
        Img[j] = distribute(generator);
      }
   

    // Time t   : Image   | Image1   | Image2
    // Time t+1 : Image2  | Image    | Image1
    // Time t+2 : Image1  | Image2   | Image
      unsigned char *t = Img2;
      Img2 = Img1;
      Img1 = Img;
      Img = t;

      if (i >= 2) {
        if (merged) {
          auto start = std::chrono::steady_clock::now();
          merge ( imgSize, Img, Img1, Img2, Tn, Bn );
          auto end = std::chrono::steady_clock::now();
          time += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
        }
        else {
          auto start = std::chrono::steady_clock::now();
          findMovingPixels ( imgSize, Img, Img1, Img2, Tn, Mp );
          updateBackground ( imgSize, Img, Mp, Bn );
          updateThreshold ( imgSize, Img, Mp, Bn, Tn );
          auto end = std::chrono::steady_clock::now();
          time += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
        }
        merge_ref ( imgSize, Img, Img1, Img2, Tn_ref, Bn_ref );
        if (!background_frame(imgSize, merged, i, Img, Img1, Img2, Bn, Tn, Bn_ref, Tn_ref, Mp)) { status=1; goto cleanup; }
      }
    }

    float kernel_time = (repeat <= 2) ? 0 : (time * 1e-3f) / (repeat - 2);
    printf("Average kernel execution time: %f (us)\n", kernel_time);
  }

  {
  // verification
  int max_error = 0;
  for (int i = 0; i < imgSize; i++) {
    if (abs(Tn[i] - Tn_ref[i]) > max_error)
      max_error = abs(Tn[i] - Tn_ref[i]);
  }
  for (int i = 0; i < imgSize; i++) {
    if (abs(Bn[i] - Bn_ref[i]) > max_error)
      max_error = abs(Bn[i] - Bn_ref[i]);
  }
  printf("Max error is %d\n", max_error);

  printf("%s\n", max_error ? "FAIL" : "PASS");
  if (max_error) status = 1;
  }

cleanup:
  if (!background_close()) status = 1;
  free(Img);
  free(Img1);
  free(Img2);
  free(Tn);
  free(Bn);
  free(Tn_ref);
  free(Bn_ref);
  free(Mp);

  return status;
}
