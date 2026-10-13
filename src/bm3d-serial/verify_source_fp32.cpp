// Separate source-FP32 golden: no bm3d.h/transforms.h or production calls.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <unistd.h>
#include "source_fp32_bodies.h"
#define cimg_display 0
#define cimg_use_png
#include "../bm3d-cuda/CImg.h"
using namespace cimg_library;
namespace source = cuda_fp32_source;

struct Match {
  unsigned count = 1;
  unsigned short offsets[15] = {};
};
static Match direct_match(const unsigned char* image,int width,int height,
                          int x,int y,int rectangle,const source::Params& params) {
  std::vector<unsigned> keys;
  unsigned shift = 0;
  for (unsigned value = params.Tn; value >= 65536; value >>= 1) ++shift;
  for (int qy = std::max(0,y-int(params.n)); qy < height-int(params.k)+1 && qy <= y+int(params.n); ++qy)
    for (int qx = x-std::min(int(params.n),rectangle); qx < width-int(params.k)+1 && qx <= x+int(params.n); ++qx) {
      if (qx == x && qy == y) continue;
      unsigned distance = 0;
      for (unsigned yy = 0; yy < params.k; ++yy)
        for (unsigned xx = 0; xx < params.k; ++xx) {
          int delta = int(image[(y+yy)*width+x+xx])-int(image[(qy+yy)*width+qx+xx]);
          distance += unsigned(delta*delta);
        }
      if (distance < params.Tn)
        keys.push_back(((distance>>shift)<<16) | ((unsigned(qy-y)&255)<<8) | (unsigned(qx-x)&255));
    }
  std::sort(keys.begin(),keys.end());
  Match match;
  while (match.count*2 <= std::min(size_t(params.N),keys.size())+1) match.count *= 2;
  for (unsigned i = 1; i < match.count; ++i) match.offsets[i-1] = static_cast<unsigned short>(keys[i-1]);
  return match;
}
static void source_dct(float* stack,unsigned layers,bool inverse) {
  // Reconstruct the CUDA warp's load / row / column / store phases using
  // ORIGINAL source 1D arithmetic bodies, not the production translation.
  for (unsigned z = 0; z < layers; ++z) {
    float shared[64];
    for (unsigned lane = 0; lane < 8; ++lane)
      for (unsigned y = 0; y < 8; ++y) shared[y*8+lane] = stack[z*64+y*8+lane];
    for (unsigned lane = 0; lane < 8; ++lane) {
      if (inverse) source::InplaceIDCTvector(shared+lane*8,1);
      else source::InplaceDCTvector(shared+lane*8,1);
    }
    for (unsigned lane = 0; lane < 8; ++lane) {
      if (inverse) source::InplaceIDCTvector(shared+lane,8);
      else source::InplaceDCTvector(shared+lane,8);
    }
    for (unsigned lane = 0; lane < 8; ++lane)
      for (unsigned y = 0; y < 8; ++y) stack[z*64+y*8+lane] = shared[y*8+lane];
  }
}
static void write_binary(const char* name,const void* data,size_t bytes) {
  std::ofstream file(name,std::ios::binary);
  file.write(static_cast<const char*>(data),std::streamsize(bytes));
  if (!file) throw std::runtime_error("Cannot write private FP32 golden artifact");
}
int main() {
  try {
    const auto begin = std::chrono::steady_clock::now();
    std::printf("Independent original-source FP32 host shim PID %ld; no standard rerun\n",long(getpid()));
    std::fflush(stdout);
    CImg<unsigned char> image("noised-bufferfly-20.png");
    image = image.get_channels(0,2).RGBtoYCbCr();
    const int width = image.width(),height = image.height();
    const size_t pixels = size_t(width)*height;
    source::Params params(19,8,16,2500,3,2.7f);
    const float sigma = 20.f;
    const long s = sigma*sigma;
    const unsigned variance[3] = {
      unsigned((66l*66l*s+129l*129l*s+25l*25l*s)/(256l*256l)),
      unsigned((38l*38l*s+74l*74l*s+112l*112l*s)/(256l*256l)),
      unsigned((112l*112l*s+94l*94l*s+18l*18l*s)/(256l*256l))};
    const source::uint2 imageDim{unsigned(width),unsigned(height)};
    const source::uint2 stacksDim{unsigned(width)-7,unsigned(height)-7};
    std::vector<float> numerator(pixels*3,0.f),denominator(pixels*3,0.f);
    std::vector<float> window = source::make_kaiser(8);
    unsigned long long groups = 0,channelStacks = 0;
    unsigned batch = 0;
    source::gridDim = {1,1,1}; source::blockIdx = {0,0,0}; source::blockDim = {8,8,1};
    for (int batchY = 0; batchY < height-5; batchY += 384)
      for (int batchX = 0; batchX < width-5; batchX += 768) {
        for (int rawY = batchY; rawY < batchY+384 && rawY < height-5; rawY += 3)
          for (int rawX = batchX; rawX < batchX+768 && rawX < width-5; rawX += 3) {
            const int x = std::min(rawX,width-8),y = std::min(rawY,height-8);
            const int rectangle = batchX+(rawX-batchX)/96*96;
            Match match = direct_match(image.data(),width,height,x,y,rectangle,params);
            const unsigned matches = match.count-1;
            const source::uint2 start{unsigned(rawX),unsigned(rawY)};
            for (unsigned channel = 0; channel < 3; ++channel) {
              float stack[16*64] = {},weight = 0;
              // Literal original gather body, evaluated for each CUDA thread.
              for (unsigned ty = 0; ty < 8; ++ty) for (unsigned tx = 0; tx < 8; ++tx) {
                source::threadIdx = {tx,ty,0};
                source::get_block(start,image.data()+channel*pixels,match.offsets,&matches,stack,imageDim,stacksDim,params);
              }
              source_dct(stack,match.count,false);
              source::hostReductionSum = 0; source::hostReductionVisits = 0;
              for (unsigned scheduled = 1; scheduled <= 64; ++scheduled) {
                unsigned tid = scheduled%64;
                source::threadIdx = {tid%8,tid/8,0};
                // Execute the original full FP32 hard-threshold payload.
                // Capture each unsigned contribution at the GPU reduction.
                // Run original source tid=0 last: only that thread observes
                // the complete exact sum and executes the original weight
                // assignment. All FP32 payloads are independent per thread.
                source::hard_treshold_block(start,stack,&weight,&matches,stacksDim,params,variance[channel]);
              }
              if (source::hostReductionVisits != 64)
                throw std::runtime_error("Original threshold body skipped a reduction contribution");
              source_dct(stack,match.count,true);
              // Literal original aggregation body with sequential host atomic
              // adds and the documented x-fastest canonical thread schedule.
              for (unsigned ty = 0; ty < 8; ++ty) for (unsigned tx = 0; tx < 8; ++tx) {
                source::threadIdx = {tx,ty,0};
                source::aggregate_block(start,stack,&weight,match.offsets,window.data(),
                  numerator.data()+channel*pixels,denominator.data()+channel*pixels,
                  &matches,imageDim,stacksDim,params);
              }
              ++channelStacks;
            }
            ++groups;
          }
        std::printf("FP32 source batch %u: %llu groups / %llu channel stacks; elapsed %.2fs\n",
          ++batch,groups,channelStacks,std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count());
        std::fflush(stdout);
      }
    CImg<unsigned char> golden(width,height,1,3,0);
    std::vector<float> raw(pixels*3);
    for (size_t i = 0; i < pixels*3; ++i) {
      if (!(denominator[i] > 0) || !std::isfinite(numerator[i]))
        throw std::runtime_error("Private source-FP32 golden has invalid aggregation");
      raw[i] = numerator[i]/denominator[i];
    }
    source::blockDim = {64,4,1};
    source::gridDim = {unsigned((width+63)/64),unsigned((height+3)/4),1};
    for (unsigned channel = 0; channel < 3; ++channel)
      for (unsigned by = 0; by < source::gridDim.y; ++by)
        for (unsigned bx = 0; bx < source::gridDim.x; ++bx) {
          source::blockIdx = {bx,by,0};
          for (unsigned ty = 0; ty < 4; ++ty) for (unsigned tx = 0; tx < 64; ++tx) {
            source::threadIdx = {tx,ty,0};
            source::aggregate_final(numerator.data()+channel*pixels,denominator.data()+channel*pixels,
                                    imageDim,golden.data()+channel*pixels);
          }
        }
    write_binary("source-fp32-ycbcr.bin",golden.data(),pixels*3);
    write_binary("source-fp32-raw.bin",raw.data(),raw.size()*sizeof(float));
    golden.YCbCrtoRGB(); golden.save("source-fp32.png");
    CImg<unsigned char> standard("denoised.png"),mathematical("oracle-full.png");
    if (standard.width() != width || standard.height() != height || standard.spectrum() != 3 ||
        mathematical.size() != golden.size()) throw std::runtime_error("Comparison image shape mismatch");
    unsigned long long errors = 0,doubleDifferences = 0,resolvedDoubleDifferences = 0;
    for (size_t i = 0; i < pixels*3; ++i) {
      if (standard.data()[i] != golden.data()[i]) {
        if (errors < 8) std::fprintf(stderr,"Source FP32 mismatch index %zu actual %u golden %u\n",
                                    i,unsigned(standard.data()[i]),unsigned(golden.data()[i]));
        ++errors;
      }
      if (standard.data()[i] != mathematical.data()[i]) {
        ++doubleDifferences;
        if (standard.data()[i] == golden.data()[i]) ++resolvedDoubleDifferences;
      }
    }
    CImg<unsigned char> reference("bufferfly.png"); reference = reference.get_channels(0,2);
    std::printf("Source FP32 golden groups %llu; channel stacks %llu; RGB values checked %zu; exact mismatches %llu\n",
                groups,channelStacks,pixels*3,errors);
    std::printf("Historical double RGB differences %llu; agreeing exactly with source FP32 %llu\n",
                doubleDifferences,resolvedDoubleDifferences);
    std::printf("Source FP32 PSNR %.12g; standard PSNR %.12g; elapsed %.2fs\n",
                reference.PSNR(golden),reference.PSNR(standard),
                std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count());
    std::puts(errors ? "FAIL original-source FP32 golden" : "PASS original-source FP32 golden: every standard RGB value exact");
    return errors ? 1 : 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr,"FAIL source FP32 shim: %s\n",error.what()); return 1;
  }
}
