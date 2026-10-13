// Independent mathematical oracle: direct SSD, cosine DCT and Hadamard matrix.
#include <cstdio>
#include <cstdlib>
#include <limits>
#include "bm3d.h"
#define cimg_display 0
#define cimg_use_png
#include "../bm3d-cuda/CImg.h"
using namespace cimg_library;
static void require(bool ok, const char* text) {
  if (!ok) { std::fprintf(stderr,"FAIL oracle: %s\n",text); std::exit(1); }
}
static double maxError = 0;
static void near(double actual, double expected, const char* stage) {
  double error = std::abs(actual-expected)/std::max(1.,std::abs(expected));
  maxError = std::max(maxError,error);
  if (!std::isfinite(actual) || !std::isfinite(expected) || error > 1e-3) {
    std::fprintf(stderr,"FAIL %s: actual %.12g expected %.12g normalized error %.12g\n",
                 stage,actual,expected,error); std::exit(1);
  }
}
static Group oracleMatch(const unsigned char* image, int width, int height, int x, int y, int rectangle) {
  std::vector<unsigned> candidates;
  for (int qy = std::max(0,y-19); qy < height-7 && qy <= y+19; ++qy)
    for (int qx = x-std::min(19,rectangle); qx < width-7 && qx <= x+19; ++qx) {
      if (qx == x && qy == y) continue;
      unsigned distance = 0;
      for (int yy = 0; yy < 8; ++yy) for (int xx = 0; xx < 8; ++xx) {
        int d = int(image[(y+yy)*width+x+xx])-int(image[(qy+yy)*width+qx+xx]);
        distance += unsigned(d*d);
      }
      if (distance < 2500*64)
        candidates.push_back(((distance/4)<<16) | ((unsigned(qy-y)&255)<<8) | (unsigned(qx-x)&255));
    }
  std::sort(candidates.begin(),candidates.end());
  Group g; g.x = x; g.y = y;
  while (2*g.count <= std::min(size_t(15),candidates.size())+1) g.count *= 2;
  for (unsigned z = 1; z < g.count; ++z) g.offsets[z-1] = static_cast<unsigned short>(candidates[z-1]);
  return g;
}
static void sameGroup(const Group& actual, const Group& expected) {
  require(actual.x == expected.x && actual.y == expected.y && actual.count == expected.count,
          "reference coordinate/group size");
  for (unsigned z = 1; z < actual.count; ++z)
    require(actual.offsets[z-1] == expected.offsets[z-1],"complete ordered packed match offsets");
}
static void matrixTransform(double* data, bool inverse) {
  double basis[8][8], out[64];
  const double pi = std::acos(-1.);
  for (int u = 0; u < 8; ++u) for (int x = 0; x < 8; ++x)
    basis[u][x] = (u ? .5 : std::sqrt(1./8))*std::cos(pi*(2*x+1)*u/16);
  for (int y = 0; y < 8; ++y) for (int x = 0; x < 8; ++x) {
    double sum = 0;
    for (int yy = 0; yy < 8; ++yy) for (int xx = 0; xx < 8; ++xx)
      sum += data[yy*8+xx] * (inverse ? basis[yy][y]*basis[xx][x] : basis[y][yy]*basis[x][xx]);
    out[y*8+x] = sum;
  }
  std::copy(out,out+64,data);
}
static int hadamardSign(unsigned row, unsigned col) {
  unsigned v = row&col, parity = 0;
  while (v) { parity ^= v&1; v >>= 1; }
  return parity ? -1 : 1;
}
static void matrixHadamard(double* values, unsigned count) {
  double out[16] = {};
  for (unsigned i = 0; i < count; ++i)
    for (unsigned j = 0; j < count; ++j) out[i] += hadamardSign(i,j)*values[j];
  std::copy(out,out+count,values);
}
static double oracleFilter(double* stack, unsigned count, unsigned variance) {
  unsigned nonzero = 0;
  const double threshold = double(2.7f)*std::sqrt(double(count*variance));
  for (int i = 0; i < 64; ++i) {
    double values[16];
    for (unsigned z = 0; z < count; ++z) values[z] = stack[z*64+i];
    matrixHadamard(values,count);
    for (unsigned z = 0; z < count; ++z) {
      if (std::abs(values[z]) < threshold) values[z] = 0;
      else ++nonzero;
    }
    matrixHadamard(values,count);
    for (unsigned z = 0; z < count; ++z) stack[z*64+i] = values[z]/count;
  }
  return 1./std::max(1u,nonzero);
}
static double checkGroup(const unsigned char* image, int width, const Group& g,
                        unsigned variance, double* expected) {
  float actual[1024]; gather(image,width,g,actual);
  for (unsigned z = 0; z < g.count; ++z) {
    int dx = z ? int(int8_t(g.offsets[z-1]&255)) : 0;
    int dy = z ? int(int8_t(g.offsets[z-1]>>8)) : 0;
    for (int y = 0; y < 8; ++y) for (int x = 0; x < 8; ++x) {
      unsigned i = z*64+y*8+x;
      expected[i] = image[(g.y+dy+y)*width+g.x+dx+x];
      require(actual[i] == expected[i],"exact gathered pixel");
    }
    matrixTransform(expected+z*64,false);
    transform2d(actual+z*64,false);
  }
  for (unsigned i = 0; i < g.count*64; ++i) near(actual[i],expected[i],"DCT cosine matrix");
  double weight = oracleFilter(expected,g.count,variance);
  float actualWeight = hard_threshold(actual,g.count,variance);
  near(actualWeight,weight,"threshold nonzero weight");
  for (unsigned i = 0; i < g.count*64; ++i) near(actual[i],expected[i],"filtered stack");
  for (unsigned z = 0; z < g.count; ++z) {
    matrixTransform(expected+z*64,true);
    transform2d(actual+z*64,true);
  }
  for (unsigned i = 0; i < g.count*64; ++i) near(actual[i],expected[i],"inverse DCT cosine matrix");
  return weight;
}
static void analytical() {
  for (unsigned n : {1u,2u,4u,8u,16u}) {
    float actual[16]; double expected[16];
    for (unsigned i = 0; i < n; ++i) actual[i] = float(expected[i] = int(i*i)-13);
    fwht(actual,n); matrixHadamard(expected,n);
    for (unsigned i = 0; i < n; ++i) require(actual[i] == expected[i],"Hadamard signed matrix exact");
    fwht(actual,n);
    for (unsigned i = 0; i < n; ++i) require(actual[i]/n == int(i*i)-13,"Hadamard inverse normalization");
  }
  float a[64]; std::fill(a,a+64,100);
  transform2d(a,false);
  near(a[0],800,"constant DC normalization");
  for (int i = 1; i < 64; ++i) near(a[i],0,"constant AC zero");
  transform2d(a,true);
  for (float v : a) near(v,100,"constant transform inverse");
  for (unsigned n : {1u,2u,4u,8u,16u}) {
    float zeroStack[1024] = {};
    float weight = hard_threshold(zeroStack,n,0);
    require(weight == 1.f/(n*64),"zero variance retains zero coefficients under strict threshold");
  }
  float boundaryStack[64] = {};
  float threshold = 2.7f*std::sqrt(625.f);
  boundaryStack[0] = threshold;
  boundaryStack[1] = std::nextafter(threshold,0.f);
  require(hard_threshold(boundaryStack,1,625) == 1.f && boundaryStack[0] == threshold &&
          boundaryStack[1] == 0,"strict hard-threshold equality and adjacent float boundary");
  for (int impulse = 0; impulse < 64; ++impulse) {
    float actual[64] = {}; double expected[64] = {};
    actual[impulse] = float(expected[impulse] = 255);
    transform2d(actual,false); matrixTransform(expected,false);
    for (int i = 0; i < 64; ++i) near(actual[i],expected[i],"all DCT impulse bases");
  }
  float numerator[] = {-.5f,.5f,1.5f,2.5f,256};
  float denominator[] = {1,1,1,1,1}; unsigned char result[5];
  final_division(numerator,denominator,result,5);
  const unsigned char expected[] = {0,0,2,2,255};
  for (int i = 0; i < 5; ++i) require(result[i] == expected[i],"lrint ties-to-even and clamp");
  std::vector<unsigned char> badShape(103*16,100);
  std::vector<Group> groups;
  bool rejected = false;
  try { match_rectangle(badShape.data(),103,16,96,0,groups); }
  catch (const std::runtime_error&) { rejected = true; }
  require(rejected,"reject undefined CUDA unsigned right-clamp offset instead of out-of-bounds read");
  std::puts("PASS independent analytical transform/rounding fixtures");
}
static void integration() {
  const int width = 25, height = 23;
  const size_t size = width*height;
  std::vector<unsigned char> image(size);
  for (int y = 0; y < height; ++y) for (int x = 0; x < width; ++x)
    image[y*width+x] = static_cast<unsigned char>((x*23+y*17+x*y*3)%256);
  std::vector<unsigned char> result;
  Workspace work(size,1);
  denoise_once(image,width,height,{625},result,work);
  std::vector<double> numerator(size,0), denominator(size,0);
  const double quarter[4][4] = {
    {double(.1924f),double(.2989f),double(.3846f),double(.4325f)},
    {double(.2989f),double(.4642f),double(.5974f),double(.6717f)},
    {double(.3846f),double(.5974f),double(.7688f),double(.8644f)},
    {double(.4325f),double(.6717f),double(.8644f),double(.9718f)}};
  size_t index = 0;
  for (int rawY = 0; rawY < height-5; rawY += 3)
    for (int rawX = 0; rawX < width-5; rawX += 3) {
      int x = std::min(rawX,width-8), y = std::min(rawY,height-8);
      Group g = oracleMatch(image.data(),width,height,x,y,0);
      require(index < work.groups.size(),"complete group list length");
      sameGroup(work.groups[index++],g);
      double stack[1024]; double weight = checkGroup(image.data(),width,g,625,stack);
      for (unsigned z = 0; z < g.count; ++z) {
        int dx = z ? int(int8_t(g.offsets[z-1]&255)) : 0;
        int dy = z ? int(int8_t(g.offsets[z-1]>>8)) : 0;
        for (int yy = 0; yy < 8; ++yy) for (int xx = 0; xx < 8; ++xx) {
          size_t pixel = (g.y+dy+yy)*width+g.x+dx+xx;
          double window = quarter[std::min(yy,7-yy)][std::min(xx,7-xx)];
          numerator[pixel] += stack[z*64+yy*8+xx]*window*weight;
          denominator[pixel] += window*weight;
        }
      }
    }
  require(index == work.groups.size(),"no omitted or extra groups");
  for (size_t i = 0; i < size; ++i) {
    near(work.num[i],numerator[i],"full weighted numerator");
    near(work.den[i],denominator[i],"full weighted denominator");
    near(work.num[i]/work.den[i],numerator[i]/denominator[i],"full final division");
    long byte = std::min(255l,std::max(0l,std::lrint(numerator[i]/denominator[i])));
    near(result[i],byte,"rounded output byte");
  }
  std::printf("PASS complete independent small-image oracle: %zu groups, %zu output pixels\n",index,size);
}
static void originalImage() {
  CImg<unsigned char> png("noised-bufferfly-20.png");
  CImg<unsigned char> reference("bufferfly.png");
  require(png.spectrum() == 4 && reference.spectrum() == 4,"exact original RGBA inputs");
  for (size_t i = 0; i < size_t(png.width())*png.height(); ++i)
    require(png.data()[3*size_t(png.width())*png.height()+i] == 255 &&
            reference.data()[3*size_t(reference.width())*reference.height()+i] == 255,
            "opaque alpha: direct RGB matches source PNM fallback");
  CImg<unsigned char> image = png.get_channels(0,2).RGBtoYCbCr();
  int width = image.width(), height = image.height();
  size_t size = size_t(width)*height;
  unsigned tested = 0, stacksTested = 0;
  // Rectangles cover batch boundaries, corners and interior. Every lane/group
  // in these rectangles is compared against direct SSD rather than column reuse.
  for (int y : {0,3,381,384,height-8})
    for (int rectangle : {0,96,672,768,960}) {
      std::vector<Group> groups;
      match_rectangle(image.data(),width,height,rectangle,y,groups);
      for (const Group& g : groups) {
        sameGroup(g,oracleMatch(image.data(),width,height,g.x,g.y,rectangle));
        if (tested%17 == 0 || g.x == width-8) {
          for (unsigned channel = 0; channel < 3; ++channel) {
            double stack[1024];
            checkGroup(image.data()+channel*size,width,g,std::vector<unsigned>{131,118,132}[channel],stack);
            ++stacksTested;
          }
        }
        ++tested;
      }
    }
  std::printf("PASS original-image oracle: %u exact groups, %u full channel stacks\n",tested,stacksTested);
}
#ifndef BM3D_ORACLE_LIBRARY
int main(int argc, char** argv) {
  analytical(); integration();
  if (argc == 1) originalImage();
  else require(argc == 2 && std::string(argv[1]) == "--fixtures","Usage: verify [--fixtures]");
  std::printf("Maximum normalized numerical error: %.9g (tolerance 1e-3)\n",maxError);
  std::puts("PASS independent BM3D oracle");
}
#endif
