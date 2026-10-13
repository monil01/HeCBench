#include <chrono>
#include <cstring>
#include <cstdlib>
#include <iostream>
#include "bm3d.h"
// Reuse checked-in image helper for PNG/color/PSNR semantics; no display/threads.
#define cimg_display 0
#define cimg_use_png
#include "../bm3d-cuda/CImg.h"
using namespace cimg_library;
#ifndef BM3D_REPEAT
#define BM3D_REPEAT 100
#endif
int main(int argc, char** argv) {
  if (argc < 4) {
    std::cerr << "Usage: " << argv[0] << " NosiyImage DenoisedImage sigma [color] [ReferenceImage]\n"
      << "   color - color image denoising (experimental only)\n"
      << "   ReferenceImage - if provided, computes and prints PSNR between the reference image and denoised image\n";
    return 1;
  }
  try {
    CImg<unsigned char> image(argv[1]);
    char* end = nullptr; float sigma = std::strtof(argv[3],&end);
    if (!*argv[3] || *end || !std::isfinite(sigma) || sigma < 0 || sigma > 65535)
      throw std::runtime_error("Invalid sigma");
    unsigned channels = argc >= 5 && std::strcmp(argv[4],"color") == 0 ? 3 : 1;
    std::cout << "Sigma = " << sigma << '\n';
    std::cout << "Color denoising: " << (channels > 1 ? "yes" : "no") << '\n';
    std::vector<unsigned> variances(channels);
    variances[0] = 625;
    if (channels == 3) {
      image = image.get_channels(0,2).RGBtoYCbCr();
      long s = sigma*sigma;
      variances[0] = unsigned((66l*66l*s+129l*129l*s+25l*25l*s)/(256l*256l));
      variances[1] = unsigned((38l*38l*s+74l*74l*s+112l*112l*s)/(256l*256l));
      variances[2] = unsigned((112l*112l*s+94l*94l*s+18l*18l*s)/(256l*256l));
    }
    std::cout << "Noise variance for individual channels (YCrCb if color): ";
    for (unsigned v : variances) std::cout << v << ' ';
    std::cout << "\nImage width: " << image.width() << " height: " << image.height() << '\n';
    if (image.width() < 8 || image.height() < 8 || image.depth() != 1)
      throw std::runtime_error("Image must be 2D and at least 8x8");
    size_t size = size_t(image.width())*image.height();
    std::vector<unsigned char> input(image.data(),image.data()+size*channels), result;
    result.resize(size*channels);
    Workspace workspace(size,channels);
    auto start = std::chrono::steady_clock::now();
    for (int repeat = 0; repeat < BM3D_REPEAT; ++repeat)
      denoise_once(input,image.width(),image.height(),variances,result,workspace);
    auto stop = std::chrono::steady_clock::now();
    double seconds = std::chrono::duration<double>(stop-start).count();
    std::cout << "Average serial execution time (s): " << seconds/BM3D_REPEAT << '\n';
    CImg<unsigned char> output(image.width(),image.height(),1,channels,0);
    std::copy(result.begin(),result.end(),output.data());
    if (channels == 3) output.YCbCrtoRGB();
    output.save(argv[2]);
    if (argc >= 6) {
      CImg<unsigned char> reference(argv[5]);
      // The original no-libpng loader converts through RGB PNM. Direct PNG
      // loading retains alpha; select the compared image channels explicitly.
      if (channels == 3 && reference.spectrum() == 4) reference = reference.get_channels(0,2);
      else if (channels == 1 && reference.spectrum() == 2) reference = reference.get_channel(0);
      std::cout << "PSNR:" << reference.PSNR(output) << '\n';
    }
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
