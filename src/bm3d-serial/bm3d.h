// Serial translation of the invoked bm3d CUDA stages. See LICENSE.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include "transforms.h"
struct Group {
  int x, y;
  unsigned count = 1;
  unsigned short offsets[15] = {};
};
static void retain(unsigned key, unsigned* keys, unsigned& count) {
  if (count == 15 && key >= keys[0]) return;
  if (count < 15) {
    unsigned i = count++;
    while (i && key > keys[i-1]) { keys[i] = keys[i-1]; --i; }
    keys[i] = key;
  } else {
    unsigned i = 1;
    while (i < 15 && key < keys[i]) { keys[i-1] = keys[i]; ++i; }
    keys[i-1] = key;
  }
}
static int displacement(unsigned short packed, bool y) {
  unsigned byte = y ? packed>>8 : packed&255;
  return byte < 128 ? int(byte) : int(byte)-256;
}
static void match_rectangle(const unsigned char* image, int width, int height,
                            int rectangle, int py, std::vector<Group>& groups) {
  const int sw = width-7, sh = height-7;
  unsigned keys[32][15] = {}, counts[32] = {};
  int px[32];
  for (int lane = 0; lane < 32; ++lane) {
    int raw = rectangle+lane*3;
    px[lane] = raw >= sw && raw < sw+2 ? sw-1 : raw;
    if (px[lane] < rectangle && px[lane] < sw)
      throw std::runtime_error("Source CUDA right-edge rectangle offset underflows for this width");
  }
  // All warp displacement partitions together enumerate precisely this range.
  for (int dy = std::max(-19,-py); dy <= 19 && py+dy < sh; ++dy)
    for (int dx = std::max(-19,-rectangle); dx <= 19; ++dx) {
      if (!dx && !dy) continue;
      unsigned columns[101] = {};
      int extent = std::min(101,std::min(width-rectangle,width-rectangle-dx));
      for (int x = 0; x < extent; ++x) {
        unsigned sum = 0;
        for (int y = 0; y < 8; ++y) {
          int diff = int(image[(py+y)*width+rectangle+x]) -
                     int(image[(py+dy+y)*width+rectangle+dx+x]);
          sum += unsigned(diff*diff);
        }
        columns[x] = sum;
      }
      for (int lane = 0; lane < 32; ++lane) {
        if (px[lane] >= sw || px[lane]+dx >= sw) continue;
        unsigned distance = 0;
        int local = px[lane]-rectangle;
        for (int x = 0; x < 8; ++x) distance += columns[local+x];
        if (distance < 160000) {
          unsigned location = (unsigned(dy)&255)<<8 | (unsigned(dx)&255);
          unsigned key = (distance>>2)<<16 | location;
          retain(key,keys[lane],counts[lane]);
        }
      }
    }
  for (int lane = 0; lane < 32; ++lane) if (px[lane] < sw) {
    Group g; g.x = px[lane]; g.y = py;
    while (g.count*2 <= counts[lane]+1) g.count *= 2;
    for (unsigned i = 0; i+1 < g.count; ++i)
      g.offsets[i] = static_cast<unsigned short>(keys[lane][counts[lane]-1-i]);
    groups.push_back(g);
  }
}
static void block_matching(const unsigned char* image, int width, int height,
                           int startX, int startY, std::vector<Group>& groups) {
  groups.clear();
  for (int row = 0; row < 128; ++row) {
    int py = startY+row*3, sh = height-7;
    if (py >= sh && py < sh+2) py = sh-1;
    else if (py >= sh) break;
    for (int rectangle = 0; rectangle < 8; ++rectangle)
      if (startX+rectangle*96 < width-5)
        match_rectangle(image,width,height,startX+rectangle*96,py,groups);
  }
}
static void transform2d(float* patch, bool inverse) {
  for (int y = 0; y < 8; ++y) {
    if (inverse) InplaceIDCTvector(patch+y*8,1);
    else InplaceDCTvector(patch+y*8,1);
  }
  for (int x = 0; x < 8; ++x) {
    if (inverse) InplaceIDCTvector(patch+x,8);
    else InplaceDCTvector(patch+x,8);
  }
}
static void fwht(float* data, unsigned count) {
  for (unsigned step = 1; step < count; step *= 2)
    for (unsigned base = 0; base < count; base += step*2)
      for (unsigned k = 0; k < step; ++k) {
        float a = data[base+k], b = data[base+k+step];
        data[base+k] = a+b; data[base+k+step] = a-b;
      }
}
static void gather(const unsigned char* image, int width, const Group& g, float* stack) {
  for (unsigned z = 0; z < g.count; ++z) {
    int dx = z ? displacement(g.offsets[z-1],false) : 0;
    int dy = z ? displacement(g.offsets[z-1],true) : 0;
    for (int y = 0; y < 8; ++y) for (int x = 0; x < 8; ++x)
      stack[z*64+y*8+x] = image[(g.y+dy+y)*width+g.x+dx+x];
  }
}
static float hard_threshold(float* stack, unsigned count, unsigned variance) {
  float threshold = 2.7f*std::sqrt(float(count*variance));
  unsigned nonzero = 0;
  for (int pixel = 0; pixel < 64; ++pixel) {
    float values[16];
    for (unsigned z = 0; z < count; ++z) values[z] = stack[z*64+pixel];
    fwht(values,count);
    for (unsigned z = 0; z < count; ++z) {
      if (std::fabs(values[z]) < threshold) values[z] = 0;
      else ++nonzero;
    }
    fwht(values,count);
    for (unsigned z = 0; z < count; ++z) stack[z*64+pixel] = values[z]/count;
  }
  return 1.f/float(std::max(1u,nonzero));
}
static void kaiser(float* window) {
  const float quarter[4][4] = {
    {.1924f,.2989f,.3846f,.4325f}, {.2989f,.4642f,.5974f,.6717f},
    {.3846f,.5974f,.7688f,.8644f}, {.4325f,.6717f,.8644f,.9718f}};
  for (int y = 0; y < 8; ++y) for (int x = 0; x < 8; ++x)
    window[y*8+x] = quarter[std::min(y,7-y)][std::min(x,7-x)];
}
static void aggregate(const Group& g, const float* stack, float weight,
                       const float* window, int width, float* num, float* den) {
  // CUDA's threads iterate z independently; preserve each thread's z order.
  for (int y = 0; y < 8; ++y) for (int x = 0; x < 8; ++x)
    for (unsigned z = 0; z < g.count; ++z) {
      int dx = z ? displacement(g.offsets[z-1],false) : 0;
      int dy = z ? displacement(g.offsets[z-1],true) : 0;
      int index = (g.y+dy+y)*width+g.x+dx+x, pixel = y*8+x;
      num[index] += stack[z*64+pixel]*window[pixel]*weight;
      den[index] += window[pixel]*weight;
    }
}
static void final_division(const float* num, const float* den, unsigned char* out, size_t size) {
  for (size_t i = 0; i < size; ++i) {
    if (!(den[i] > 0) || !std::isfinite(num[i]) || !std::isfinite(den[i]))
      throw std::runtime_error("Nonfinite or uncovered aggregation pixel");
    long value = std::lrint(num[i]/den[i]);
    out[i] = static_cast<unsigned char>(std::min(255l,std::max(0l,value)));
  }
}
struct Workspace {
  std::vector<float> num, den;
  std::vector<Group> groups;
  float window[64];
  Workspace(size_t pixels, unsigned channels) : num(pixels*channels), den(pixels*channels) {
    groups.reserve(256*128); kaiser(window);
  }
};
static void denoise_once(const std::vector<unsigned char>& image, int width, int height,
                        const std::vector<unsigned>& variances,
                        std::vector<unsigned char>& result, Workspace& work) {
  size_t size = size_t(width)*height;
  unsigned channels = unsigned(variances.size());
  std::fill(work.num.begin(),work.num.end(),0);
  std::fill(work.den.begin(),work.den.end(),0);
  auto& num = work.num; auto& den = work.den; auto& groups = work.groups;
  const float* window = work.window;
  float stack[16*64];
  for (int startY = 0; startY < height-5; startY += 128*3)
    for (int startX = 0; startX < width-5; startX += 256*3) {
      block_matching(image.data(),width,height,startX,startY,groups);
      for (unsigned channel = 0; channel < channels; ++channel)
        for (const Group& g : groups) {
          gather(image.data()+channel*size,width,g,stack);
          for (unsigned z = 0; z < g.count; ++z) transform2d(stack+z*64,false);
          float weight = hard_threshold(stack,g.count,variances[channel]);
          for (unsigned z = 0; z < g.count; ++z) transform2d(stack+z*64,true);
          aggregate(g,stack,weight,window,width,num.data()+channel*size,den.data()+channel*size);
        }
    }
  result.resize(size*channels);
  for (unsigned channel = 0; channel < channels; ++channel)
    final_division(num.data()+channel*size,den.data()+channel*size,result.data()+channel*size,size);
}
