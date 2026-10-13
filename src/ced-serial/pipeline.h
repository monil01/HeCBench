// Derived from ced-cuda/main.cu and kernel_reference.cu; see LICENSE.
#pragma once
#include <algorithm>
#include <cmath>
#include <vector>
using Image = std::vector<unsigned char>;

static void gaussian(const Image& data, Image& out, int cols, int height, int width) {
  const float weights[9] = {.0625f,.125f,.0625f,.125f,.25f,.125f,.0625f,.125f,.0625f};
  for (int row = 1; row <= height; ++row)
    for (int col = 1; col <= width; ++col) {
      int sum = 0, k = 0;
      for (int y = -1; y <= 1; ++y)
        for (int x = -1; x <= 1; ++x)
          sum += weights[k++] * data[(row+y)*cols+col+x];
      out[row*cols+col] = static_cast<unsigned char>(std::min(255,std::max(0,sum)));
    }
}
static void sobel(const Image& data, Image& out, Image& theta, int cols, int height, int width) {
  const int sx[9] = {-1,0,1,-2,0,2,-1,0,1}, sy[9] = {-1,-2,-1,0,0,0,1,2,1};
  const float pi = 3.14159265f;
  for (int row = 1; row <= height; ++row)
    for (int col = 1; col <= width; ++col) {
      float sumx = 0, sumy = 0;
      int k = 0, pos = row*cols+col;
      for (int y = -1; y <= 1; ++y)
        for (int x = -1; x <= 1; ++x) {
          int pixel = data[(row+y)*cols+col+x];
          sumx += sx[k]*pixel; sumy += sy[k]*pixel; ++k;
        }
      out[pos] = static_cast<unsigned char>(std::min(255,std::max(0,int(std::hypot(sumx,sumy)))));
      float angle = std::atan2(sumy,sumx);
      if (angle < 0) angle = std::fmod(angle+2*pi,2*pi);
      if (angle <= pi/8) theta[pos] = 0;
      else if (angle <= 3*pi/8) theta[pos] = 45;
      else if (angle <= 5*pi/8) theta[pos] = 90;
      else if (angle <= 7*pi/8) theta[pos] = 135;
      else if (angle <= 9*pi/8) theta[pos] = 0;
      else if (angle <= 11*pi/8) theta[pos] = 45;
      else if (angle <= 13*pi/8) theta[pos] = 90;
      else if (angle <= 15*pi/8) theta[pos] = 135;
      else theta[pos] = 0;
    }
}
static void nonmax(const Image& data, Image& out, const Image& theta,
                   int cols, int height, int width) {
  for (int row = 1; row <= height; ++row)
    for (int col = 1; col <= width; ++col) {
      int p = row*cols+col, a = p, b = p;
      switch(theta[p]) {
        case 0: a = p+1; b = p-1; break;
        case 45: a = p-cols+1; b = p+cols-1; break;
        case 90: a = p-cols; b = p+cols; break;
        case 135: a = p-cols-1; b = p+cols+1; break;
        default: out[p] = data[p]; continue;
      }
      out[p] = data[p] <= data[a] || data[p] <= data[b] ? 0 : data[p];
    }
}
static void hysteresis(const Image& data, Image& out, int cols, int height, int width) {
  const float low = 10, high = 70, middle = (low+high)/2;
  for (int row = 1; row <= height; ++row)
    for (int col = 1; col <= width; ++col) {
      int p = row*cols+col;
      if (data[p] >= high) out[p] = 255;
      else if (data[p] <= low) out[p] = 0;
      else out[p] = data[p] >= middle ? 255 : 0;
    }
}
static void canny(Image& buffer0, Image& buffer1, Image& theta,
                  int cols, int height, int width) {
  gaussian(buffer0,buffer1,cols,height,width);
  sobel(buffer1,buffer0,theta,cols,height,width);
  nonmax(buffer0,buffer1,theta,cols,height,width);
  hysteresis(buffer1,buffer0,cols,height,width);
}
