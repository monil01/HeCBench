// Full original-image validation. Does not repeat the standard timing job.
#define BM3D_ORACLE_LIBRARY
#include "verify.cpp"
#include <chrono>
#include <unistd.h>

static double cosineBasis[8][8];
static int signs[16][16];
static void initializeMatrices() {
  for (int frequency = 0; frequency < 8; ++frequency)
    for (int sample = 0; sample < 8; ++sample)
      cosineBasis[frequency][sample] = (frequency ? .5 : std::sqrt(1./8))*
        std::cos(std::acos(-1.)*(2*sample+1)*frequency/16);
  for (unsigned i = 0; i < 16; ++i)
    for (unsigned j = 0; j < 16; ++j) signs[i][j] = hadamardSign(i,j);
}
static void denseDCT(double* data, bool inverse) {
  double temp[64], out[64];
  for (int row = 0; row < 8; ++row) for (int col = 0; col < 8; ++col) {
    double sum = 0;
    for (int i = 0; i < 8; ++i)
      sum += data[row*8+i]*(inverse ? cosineBasis[i][col] : cosineBasis[col][i]);
    temp[row*8+col] = sum;
  }
  for (int row = 0; row < 8; ++row) for (int col = 0; col < 8; ++col) {
    double sum = 0;
    for (int i = 0; i < 8; ++i)
      sum += temp[i*8+col]*(inverse ? cosineBasis[i][row] : cosineBasis[row][i]);
    out[row*8+col] = sum;
  }
  std::copy(out,out+64,data);
}
static unsigned matrixThreshold(double* stack, unsigned count, unsigned variance) {
  unsigned nonzero = 0;
  double threshold = double(2.7f)*std::sqrt(double(count*variance));
  for (int pixel = 0; pixel < 64; ++pixel) {
    double values[16] = {}, recovered[16] = {};
    for (unsigned i = 0; i < count; ++i)
      for (unsigned j = 0; j < count; ++j) values[i] += signs[i][j]*stack[j*64+pixel];
    for (unsigned i = 0; i < count; ++i) {
      if (std::abs(values[i]) < threshold) values[i] = 0;
      else ++nonzero;
    }
    for (unsigned i = 0; i < count; ++i)
      for (unsigned j = 0; j < count; ++j) recovered[i] += signs[i][j]*values[j];
    for (unsigned i = 0; i < count; ++i) stack[i*64+pixel] = recovered[i]/count;
  }
  return std::max(1u,nonzero);
}
static unsigned long long failures = 0;
static double maximumError = 0;
static void compare(double actual, double expected, const char* stage, size_t index) {
  double error = std::abs(actual-expected)/std::max(1.,std::abs(expected));
  maximumError = std::max(maximumError,error);
  if (!std::isfinite(actual) || !std::isfinite(expected) || error > 1e-3) {
    if (failures < 12)
      std::fprintf(stderr,"Mismatch %s index %zu actual %.12g expected %.12g error %.12g\n",
                   stage,index,actual,expected,error);
    ++failures;
  }
}
int main() {
  const auto start = std::chrono::steady_clock::now();
  std::printf("Full-size validation PID %ld; tolerance 1e-3; one oracle computation, no standard rerun\n",long(getpid()));
  std::fflush(stdout);
  initializeMatrices();
  // Check separable independent matrix implementation against the original
  // dense double oracle on every impulse before processing original data.
  for (int impulse = 0; impulse < 64; ++impulse) {
    double a[64] = {}, b[64] = {}; a[impulse] = b[impulse] = 255;
    denseDCT(a,false); matrixTransform(b,false);
    for (int i = 0; i < 64; ++i) require(std::abs(a[i]-b[i]) < 1e-10,"separable cosine matrix identity");
  }
  CImg<unsigned char> noisy("noised-bufferfly-20.png");
  CImg<unsigned char> image = noisy.get_channels(0,2).RGBtoYCbCr();
  const int width = image.width(), height = image.height();
  const size_t pixels = size_t(width)*height;
  const unsigned variance[3] = {131,118,132};
  std::vector<double> num(pixels*3,0), den(pixels*3,0);
  const double quarter[4][4] = {
    {double(.1924f),double(.2989f),double(.3846f),double(.4325f)},
    {double(.2989f),double(.4642f),double(.5974f),double(.6717f)},
    {double(.3846f),double(.5974f),double(.7688f),double(.8644f)},
    {double(.4325f),double(.6717f),double(.8644f),double(.9718f)}};
  unsigned long long groupCount = 0, stackCount = 0, roundedMismatches = 0;
  unsigned batches = 0;
  std::vector<Group> actualGroups;
  for (int batchY = 0; batchY < height-5; batchY += 384)
    for (int batchX = 0; batchX < width-5; batchX += 768) {
      block_matching(image.data(),width,height,batchX,batchY,actualGroups);
      size_t index = 0;
      for (int rawY = batchY; rawY < batchY+384 && rawY < height-5; rawY += 3)
        for (int rawX = batchX; rawX < batchX+768 && rawX < width-5; rawX += 3) {
          int x = std::min(rawX,width-8), y = std::min(rawY,height-8);
          int rectangle = batchX+(rawX-batchX)/96*96;
          Group expected = oracleMatch(image.data(),width,height,x,y,rectangle);
          require(index < actualGroups.size(),"full batch reference count");
          sameGroup(actualGroups[index++],expected);
          ++groupCount;
          for (unsigned channel = 0; channel < 3; ++channel) {
            double stack[1024];
            const unsigned char* data = image.data()+channel*pixels;
            for (unsigned z = 0; z < expected.count; ++z) {
              int dx = z ? int(int8_t(expected.offsets[z-1]&255)) : 0;
              int dy = z ? int(int8_t(expected.offsets[z-1]>>8)) : 0;
              for (int py = 0; py < 8; ++py) for (int px = 0; px < 8; ++px)
                stack[z*64+py*8+px] = data[(y+dy+py)*width+x+dx+px];
              denseDCT(stack+z*64,false);
            }
            double weight = 1./matrixThreshold(stack,expected.count,variance[channel]);
            for (unsigned z = 0; z < expected.count; ++z) denseDCT(stack+z*64,true);
            for (unsigned z = 0; z < expected.count; ++z) {
              int dx = z ? int(int8_t(expected.offsets[z-1]&255)) : 0;
              int dy = z ? int(int8_t(expected.offsets[z-1]>>8)) : 0;
              for (int py = 0; py < 8; ++py) for (int px = 0; px < 8; ++px) {
                size_t pixel = channel*pixels+(y+dy+py)*width+x+dx+px;
                double window = quarter[std::min(py,7-py)][std::min(px,7-px)];
                num[pixel] += stack[z*64+py*8+px]*window*weight;
                den[pixel] += window*weight;
              }
            }
            ++stackCount;
          }
        }
      require(index == actualGroups.size(),"full batch no extra references");
      std::printf("Oracle batch %u: %llu groups, %llu channel stacks; elapsed %.2fs\n",++batches,
        groupCount,stackCount,std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count());
      std::fflush(stdout);
    }
  std::vector<unsigned char> input(image.data(),image.data()+pixels*3), result;
  Workspace workspace(pixels,3);
  denoise_once(input,width,height,{131,118,132},result,workspace);
  CImg<unsigned char> oracleImage(width,height,1,3,0);
  unsigned long long rawFailures = 0, boundaryReported = 0;
  double rawMaximumError = 0, rawMaximumAbsolute = 0, mismatchedMaximumAbsolute = 0;
  for (size_t i = 0; i < pixels*3; ++i) {
    require(den[i] > 0 && std::isfinite(num[i]),"full oracle coverage/finiteness");
    unsigned long long before = failures;
    compare(workspace.num[i]/workspace.den[i],num[i]/den[i],"unrounded YCbCr",i);
    rawFailures += failures-before;
    double actualRaw = workspace.num[i]/workspace.den[i], expectedRaw = num[i]/den[i];
    double absolute = std::abs(actualRaw-expectedRaw);
    rawMaximumError = std::max(rawMaximumError,absolute/std::max(1.,std::abs(expectedRaw)));
    rawMaximumAbsolute = std::max(rawMaximumAbsolute,absolute);
    long expected = std::min(255l,std::max(0l,std::lrint(num[i]/den[i])));
    oracleImage.data()[i] = static_cast<unsigned char>(expected);
    if (result[i] != expected) {
      ++roundedMismatches;
      mismatchedMaximumAbsolute = std::max(mismatchedMaximumAbsolute,absolute);
      if (boundaryReported++ < 12)
        std::printf("Rounding boundary index %zu float %.12g double %.12g delta %.12g rounded %u/%ld\n",
                    i,actualRaw,expectedRaw,absolute,unsigned(result[i]),expected);
    }
    compare(result[i],expected,"rounded YCbCr",i);
  }
  oracleImage.YCbCrtoRGB();
  CImg<unsigned char> standard("denoised.png");
  require(standard.width() == width && standard.height() == height && standard.spectrum() == 3,
          "complete standard image shape");
  unsigned long long rgbMismatches = 0;
  for (size_t i = 0; i < pixels*3; ++i) {
    if (standard.data()[i] != oracleImage.data()[i]) ++rgbMismatches;
    compare(standard.data()[i],oracleImage.data()[i],"standard RGB vs full oracle",i);
  }
  oracleImage.save("oracle-full.png");
  std::printf("Full-size groups %llu; channel stacks %llu; raw YCbCr failures %llu; rounded differences %llu; RGB differences %llu\n",
              groupCount,stackCount,rawFailures,roundedMismatches,rgbMismatches);
  std::printf("Raw maximum normalized error %.12g; raw maximum absolute error %.12g; rounded-mismatch maximum raw absolute error %.12g\n",
              rawMaximumError,rawMaximumAbsolute,mismatchedMaximumAbsolute);
  CImg<unsigned char> reference("bufferfly.png");
  reference = reference.get_channels(0,2);
  std::printf("Full double-oracle PSNR %.12g; standard PSNR %.12g\n",
              reference.PSNR(oracleImage),reference.PSNR(standard));
  std::printf("Numerical failures %llu; maximum normalized error %.12g; elapsed %.2fs\n",failures,maximumError,
    std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count());
  std::puts(failures ? "FAIL full independent original-image oracle" : "PASS full independent original-image oracle");
  return failures ? 1 : 0;
}
