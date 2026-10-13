// Serial host driver for ced; source attribution and terms in LICENSE.
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include "pipeline.h"

struct Params {
  int device = 0, n_gpu_threads = 16, n_threads = 4, n_warmup = 10, n_reps = 100;
  float alpha = .2f;
  std::string file_name = "input/peppa/", comparison_file = "output/peppa/";
};
static void usage() {
  std::fprintf(stderr,
    "\nUsage: ./cedd [options]\nGeneral options:\n"
    "    -h        help\n    -d <D>    device compatibility option (default=0)\n"
    "    -i <I>    device threads per block (default=16; controls covered extent)\n"
    "    -t <T>    host threads compatibility option (default=4)\n"
    "    -w <W>    warmup frames (default=10)\n"
    "    -r <R>    repetition frames (default=100)\n"
    "    -a <A>    host fraction (default=0.2; outside [0,1] is dynamic)\n"
    "    -f <F>    input folder prefix (default=input/peppa/)\n"
    "    -c <C>    comparison folder prefix (default=output/peppa/)\n"
    "    -x        display requires OpenCV and is unavailable in this plain CPU build\n");
}
static int integer(const char* text) {
  char* end = nullptr; long n = std::strtol(text,&end,10);
  if (!*text || *end || n < 0 || n > INT_MAX) throw std::runtime_error("Invalid integer option");
  return int(n);
}
static Params parse(int argc, char** argv) {
  Params p; int opt;
  while ((opt = getopt(argc,argv,"hd:i:t:w:r:a:f:c:x")) >= 0) {
    switch (opt) {
      case 'h': usage(); std::exit(0);
      case 'd': p.device = integer(optarg); break;
      case 'i': p.n_gpu_threads = integer(optarg); break;
      case 't': p.n_threads = integer(optarg); break;
      case 'w': p.n_warmup = integer(optarg); break;
      case 'r': p.n_reps = integer(optarg); break;
      case 'a': {
        char* end = nullptr; p.alpha = std::strtof(optarg,&end);
        if (!*optarg || *end || !std::isfinite(p.alpha)) throw std::runtime_error("Invalid alpha");
        break;
      }
      case 'f': p.file_name = optarg; break;
      case 'c': p.comparison_file = optarg; break;
      case 'x': throw std::runtime_error("Display unavailable: source default OPENCV=no");
      default: usage(); throw std::runtime_error("Unrecognized option");
    }
  }
  if (optind != argc || p.n_gpu_threads > 16 ||
      p.n_warmup > INT_MAX-p.n_reps || p.n_warmup+p.n_reps == 0 ||
      (p.alpha == 1 && !p.n_threads) ||
      (p.alpha != 1 && !p.n_gpu_threads) ||
      (p.alpha > 0 && p.alpha < 1 && !p.n_threads))
    throw std::runtime_error("Invalid frame count or worker configuration");
  return p;
}
static Image read_image(const std::string& name, bool header, int& rows, int& cols) {
  FILE* fp = std::fopen(name.c_str(),"r");
  if (!fp) throw std::runtime_error("Failed to open the file "+name+". Exit");
  if (header && (std::fscanf(fp,"%d%d",&rows,&cols) != 2 || rows < 3 || cols < 3 ||
                 rows > INT_MAX/cols)) {
    std::fclose(fp); throw std::runtime_error("Invalid dimensions: "+name);
  }
  Image pixels(size_t(rows)*cols);
  for (unsigned char& pixel : pixels) {
    int v;
    if (std::fscanf(fp,"%d",&v) != 1 || v < 0 || v > 255) {
      std::fclose(fp); throw std::runtime_error("Invalid/truncated pixel data: "+name);
    }
    pixel = static_cast<unsigned char>(v);
  }
  int extra;
  bool trailing = std::fscanf(fp,"%d",&extra) == 1;
  std::fclose(fp);
  if (trailing) throw std::runtime_error("Extra pixel data: "+name);
  return pixels;
}
static int verify(const std::vector<Image>& output, int rows, int cols, const Params& p) {
  unsigned long long errors = 0, checked = 0;
  for (size_t frame = 0; frame < output.size(); ++frame) {
    int r = rows, c = cols;
    Image expected = read_image(p.comparison_file+std::to_string(frame)+".txt",false,r,c);
    for (int y = 0; y < rows; ++y) for (int x = 0; x < cols; ++x)
      if (y > 3 && y < rows-32 && x > 3 && x < cols-32) {
        ++checked;
        if (output[frame][y*cols+x] != expected[y*cols+x]) ++errors;
      }
  }
  float ratio = float(errors)/float(size_t(rows)*cols*output.size());
  std::fprintf(stderr,"Verification: %llu mismatches / %llu checked pixels; source ratio %.9g\n",
               errors,checked,ratio);
  if (!checked) { std::puts("Test failed: no pixels inside source verification region"); return -1; }
  if (ratio >= 1e-6) { std::printf("Test failed with %llu errors\n",errors); return -1; }
  return 0;
}
#ifndef CED_ORACLE
int main(int argc, char** argv) {
  try {
    Params p = parse(argc,argv);
    int n = p.n_warmup+p.n_reps, rows = 0, cols = 0;
    std::vector<Image> input;
    for (int i = 0; i < n; ++i) {
      int r = 0, c = 0;
      input.push_back(read_image(p.file_name+std::to_string(i)+".txt",true,r,c));
      if (i && (r != rows || c != cols)) throw std::runtime_error("Frame dimensions differ");
      rows = r; cols = c;
    }
    std::vector<Image> output(n,Image(size_t(rows)*cols));
    Image buffer0(size_t(rows)*cols), buffer1(buffer0.size(),0), theta(buffer0.size(),0);
    Image cpuBuffer1(buffer0.size(),0), cpuTheta(buffer0.size(),0);
    // Static source order: GPU suffix first, then CPU prefix. Dynamic source's
    // single proxy consumes every frame on its GPU loop before its CPU loop.
    int cut = p.alpha >= 0 && p.alpha <= 1 ? int(n*p.alpha) : 0;
    auto start = std::chrono::steady_clock::now();
    for (int i = cut; i < n; ++i) {
      buffer0 = input[i];
      canny(buffer0,buffer1,theta,cols,(rows-2)/p.n_gpu_threads*p.n_gpu_threads,
            (cols-2)/p.n_gpu_threads*p.n_gpu_threads);
      output[i] = buffer0;
    }
    // CPU proxy had separate intermediate buffers in CUDA host driver.
    for (int i = 0; i < cut; ++i) {
      buffer0 = input[i];
      canny(buffer0,cpuBuffer1,cpuTheta,cols,rows-2,cols-2);
      output[i] = buffer0;
    }
    auto end = std::chrono::steady_clock::now();
    double us = std::chrono::duration_cast<std::chrono::microseconds>(end-start).count();
    // The source times warmup and repetition frames together despite help text.
    std::printf("Total time %lf secs \n",us/1e6);
    int status = verify(output,rows,cols,p);
    std::puts(status == 0 ? "PASS" : "FAIL");
    return status == 0 ? 0 : 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what()); return 1;
  }
}
#endif
