#include "kernel.h"
#include <cmath>
#include <cstdlib>
#include <cstdio>

static unsigned char threshold_byte(float value) {
  const float clipped=fmaxf(value,20.f);
  // Source values are in[20,296). Its direct float-to-byte conversion is
  // undefined above255. Define the original host's observed low-byte store:
  // truncate into a representable unsigned integer, then defined modulo256.
  if (!std::isfinite(clipped) || clipped<0 || clipped>65535.f) {
    std::fprintf(stderr,"Invalid source threshold\n");
    std::exit(EXIT_FAILURE);
  }
  return static_cast<unsigned char>(static_cast<unsigned int>(clipped));
}

void findMovingPixels(
  const size_t imgSize,
  const unsigned char *__restrict Img,
  const unsigned char *__restrict Img1,
  const unsigned char *__restrict Img2,
  const unsigned char *__restrict Tn,
        unsigned char *__restrict Mp) // moving pixel map
{
  for (size_t i = 0; i < imgSize; i++) {
    if ( abs(Img[i] - Img1[i]) > Tn[i] || abs(Img[i] - Img2[i]) > Tn[i] )
      Mp[i] = 255;
    else
      Mp[i] = 0;
  }
}

// alpha = 0.92
void updateBackground(
  const size_t imgSize,
  const unsigned char *__restrict Img,
  const unsigned char *__restrict Mp,
        unsigned char *__restrict Bn)
{
  for (size_t i = 0; i < imgSize; i++) {
    if ( Mp[i] == 0 ) Bn[i] = 0.92 * Bn[i] + 0.08 * Img[i];
  }
}

// alpha = 0.92, c = 3
void updateThreshold(
  const size_t imgSize,
  const unsigned char *__restrict Img,
  const unsigned char *__restrict Mp,
  const unsigned char *__restrict Bn,
        unsigned char *__restrict Tn)
{
  for (size_t i = 0; i < imgSize; i++) {
    if (Mp[i] == 0) {
      float th = 0.92 * Tn[i] + 0.24 * (Img[i] - Bn[i]);
      Tn[i] = threshold_byte(th);
    }
  }
}

//
// merge three kernels into a single kernel
//
void merge(
  const size_t imgSize,
  const unsigned char *__restrict Img,
  const unsigned char *__restrict Img1,
  const unsigned char *__restrict Img2,
        unsigned char *__restrict Tn,
        unsigned char *__restrict Bn)
{
  for (size_t i = 0; i < imgSize; i++) {
    if ( abs(Img[i] - Img1[i]) <= Tn[i] && abs(Img[i] - Img2[i]) <= Tn[i] ) {
      // update background
      Bn[i] = 0.92 * Bn[i] + 0.08 * Img[i];

      // update threshold
      float th = 0.92 * Tn[i] + 0.24 * (Img[i] - Bn[i]);
      Tn[i] = threshold_byte(th);
    }
  }
}
