// Compare production values against artifacts from the separate audited oracle.
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include "bm3d.h"
#define cimg_display 0
#define cimg_use_png
#include "../bm3d-cuda/CImg.h"
using namespace cimg_library;
static void read_exact(const char* name,void* destination,size_t bytes) {
  std::ifstream input(name,std::ios::binary);
  input.read(static_cast<char*>(destination),std::streamsize(bytes));
  char extra;
  if (!input || input.read(&extra,1)) throw std::runtime_error("Missing/truncated/extra FP32 golden data");
}
int main() {
  try {
    static_assert(sizeof(float) == 4,"Source golden requires binary32");
    CImg<unsigned char> image("noised-bufferfly-20.png");
    image = image.get_channels(0,2).RGBtoYCbCr();
    size_t pixels = size_t(image.width())*image.height(),values = pixels*3;
    std::vector<float> goldenRaw(values);
    std::vector<unsigned char> goldenBytes(values),actual;
    read_exact("source-fp32-raw.bin",goldenRaw.data(),values*sizeof(float));
    read_exact("source-fp32-ycbcr.bin",goldenBytes.data(),values);
    std::vector<unsigned char> input(image.data(),image.data()+values);
    Workspace workspace(pixels,3);
    // One validation computation; not a standard 100-repeat job.
    denoise_once(input,image.width(),image.height(),{131,118,132},actual,workspace);
    unsigned long long rawErrors = 0,byteErrors = 0;
    for (size_t i = 0; i < values; ++i) {
      float value = workspace.num[i]/workspace.den[i];
      if (std::memcmp(&value,&goldenRaw[i],sizeof(float))) {
        if (rawErrors < 5) std::fprintf(stderr,"First raw FP32 difference index %zu actual %.12g source %.12g\n",
                                      i,double(value),double(goldenRaw[i]));
        ++rawErrors;
      }
      if (actual[i] != goldenBytes[i]) {
        if (byteErrors < 5) std::fprintf(stderr,"First YCbCr difference index %zu actual %u source %u\n",
                                       i,unsigned(actual[i]),unsigned(goldenBytes[i]));
        ++byteErrors;
      }
    }
    std::printf("Every %zu source-FP32 raw value checked bit-exact: %llu mismatches\n",values,rawErrors);
    std::printf("Every %zu source-FP32 YCbCr byte checked exactly: %llu mismatches\n",values,byteErrors);
    std::puts(rawErrors || byteErrors ? "FAIL source-FP32 prequantization comparison" : "PASS source-FP32 prequantization and rounded YCbCr: all values exact");
    return rawErrors || byteErrors ? 1 : 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr,"FAIL FP32 artifact comparison: %s\n",error.what()); return 1;
  }
}
