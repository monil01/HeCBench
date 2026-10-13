// Independent fixtures and complete stage-by-stage original CPU comparison.
#define CED_ORACLE
#include "main.cpp"
#include "reference_cpu.h"
#include <cstring>
std::vector<unsigned char> reference_gaussian, reference_sobel, reference_nonmax;

static void require(bool ok, const char* text) {
  if (!ok) { std::fprintf(stderr,"FAIL oracle: %s\n",text); std::exit(1); }
}
static void exact(const Image& actual, const Image& expected, const char* stage, int frame) {
  require(actual.size() == expected.size(),"image size");
  for (size_t i = 0; i < actual.size(); ++i) if (actual[i] != expected[i]) {
    std::fprintf(stderr,"FAIL frame %d %s pixel %zu actual=%u expected=%u\n",
                 frame,stage,i,unsigned(actual[i]),unsigned(expected[i]));
    std::exit(1);
  }
}
static void fixtures() {
  const int rows = 7, cols = 9;
  Image in(rows*cols,255), out(in.size(),93), theta(in.size(),17);
  gaussian(in,out,cols,rows-2,cols-2);
  for (int y = 1; y < rows-1; ++y) for (int x = 1; x < cols-1; ++x)
    require(out[y*cols+x] == 247,"Gaussian per-term integer truncation at 255");
  std::fill(in.begin(),in.end(),15);
  gaussian(in,out,cols,rows-2,cols-2);
  require(out[3*cols+4] == 7,"Gaussian truncation differs from sum-then-round");
  require(out.front() == 93 && out.back() == 93,"Gaussian leaves boundary unchanged");
  for (int axis = 0; axis < 2; ++axis) {
    for (int y = 0; y < rows; ++y) for (int x = 0; x < cols; ++x)
      in[y*cols+x] = static_cast<unsigned char>((axis ? y : x)*10);
    sobel(in,out,theta,cols,rows-2,cols-2);
    require(out[3*cols+4] == 80,"analytical Sobel gradient magnitude");
    require(theta[3*cols+4] == (axis ? 90 : 0),"analytical Sobel angle");
    for (unsigned char& value : in) value = 255-value;
    sobel(in,out,theta,cols,rows-2,cols-2);
    require(out[3*cols+4] == 80 && theta[3*cols+4] == (axis ? 90 : 0),
            "negative gradient angle wrap");
  }
  for (int direction : {0,45,90,135}) {
    std::fill(in.begin(),in.end(),80); std::fill(theta.begin(),theta.end(),direction);
    nonmax(in,out,theta,cols,rows-2,cols-2);
    require(out[3*cols+4] == 0,"equal neighbor suppression");
    in[3*cols+4] = 81;
    nonmax(in,out,theta,cols,rows-2,cols-2);
    require(out[3*cols+4] == 81,"strict local maximum kept");
  }
  std::fill(theta.begin(),theta.end(),17);
  nonmax(in,out,theta,cols,rows-2,cols-2);
  require(out[3*cols+4] == in[3*cols+4],"nonmax default direction copy");
  for (int value = 0; value < 256; ++value) {
    std::fill(in.begin(),in.end(),value);
    hysteresis(in,out,cols,rows-2,cols-2);
    require(out[3*cols+4] == (value >= 40 ? 255 : 0),"all 256 threshold magnitudes");
  }
  // Non-divisible CUDA grid: only the explicit covered extent is touched.
  std::fill(out.begin(),out.end(),93);
  gaussian(in,out,cols,4,4);
  require(out[4*cols+4] == 247 && out[4*cols+5] == 93 && out[5*cols+4] == 93,
          "GPU floor grid coverage");
  std::puts("PASS analytical fixtures (separate synthetic inputs)");
}
int main(int argc, char** argv) {
  try {
    fixtures();
    if (argc == 2 && std::strcmp(argv[1],"--fixtures") == 0) return 0;
    require(argc == 1,"Usage: verify [--fixtures]");
    // Exercise the driver parser without replacing its dataset arguments.
    char name[] = "verify", a[] = "-a", zero[] = "0";
    char* args[] = {name,a,zero,nullptr};
    Params p = parse(3,args);
    require(p.n_warmup == 10 && p.n_reps == 100 && p.alpha == 0,"original defaults");
    int rows = 0, cols = 0;
    std::vector<Image> outputs;
    unsigned long long stagePixels = 0;
    for (int frame = 0; frame < 110; ++frame) {
      int r = 0, c = 0;
      Image input = read_image("input/peppa/"+std::to_string(frame)+".txt",true,r,c);
      if (frame) require(r == rows && c == cols,"constant dataset dimensions");
      rows = r; cols = c;
      require((rows-2)%16 == 0 && (cols-2)%16 == 0,"standard CUDA grid equals CPU interior");
      Image ref0 = input, ref1(input.size(),0), refTheta(input.size(),0);
      run_cpu_reference(ref0.data(),ref1.data(),refTheta.data(),rows,cols,1,frame);
      Image actual0 = input, actual1(input.size(),0), actualTheta(input.size(),0);
      gaussian(actual0,actual1,cols,rows-2,cols-2);
      exact(actual1,reference_gaussian,"Gaussian",frame);
      sobel(actual1,actual0,actualTheta,cols,rows-2,cols-2);
      exact(actual0,reference_sobel,"Sobel",frame);
      exact(actualTheta,refTheta,"theta",frame);
      nonmax(actual0,actual1,actualTheta,cols,rows-2,cols-2);
      exact(actual1,reference_nonmax,"nonmaximum suppression",frame);
      hysteresis(actual1,actual0,cols,rows-2,cols-2);
      exact(actual0,ref0,"hysteresis",frame);
      Image full = input, intermediate(input.size(),0), directions(input.size(),0);
      canny(full,intermediate,directions,cols,rows-2,cols-2);
      exact(full,ref0,"full pipeline",frame);
      outputs.push_back(actual0);
      stagePixels += 5ull*input.size();
    }
    require(verify(outputs,rows,cols,p) == 0,"original golden frame verification");
    std::printf("PASS CPU source oracle: 110 frames, %dx%d, %llu stage pixels byte-exact\n",
                rows,cols,stagePixels);
  } catch (const std::exception& e) {
    std::fprintf(stderr,"FAIL oracle: %s\n",e.what()); return 1;
  }
}
