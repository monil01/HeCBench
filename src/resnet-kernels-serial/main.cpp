#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
using Vec = std::vector<float>;

static Vec read_data(const std::string &name, size_t count) {
  const char *dir = std::getenv("RESNET_DATA_DIR");
  std::string path = std::string(dir ? dir : "data") + "/" + name + ".bin";
  std::ifstream f(path, std::ios::binary);
  Vec v(count);
  if (!f || !f.read(reinterpret_cast<char *>(v.data()), count * sizeof(float)))
    throw std::runtime_error("Missing or short parameter file: " + path);
  for (float x : v) if (!std::isfinite(x))
    throw std::runtime_error("Nonfinite parameter: " + path);
  return v; // CUDA consumes prefixes of the shared 1024-channel files.
}

struct Parameters {
  int mode, ni, no;
  Vec input, weight, bias, scale;
};

static Parameters load(int mode) {
  Parameters p;
  p.mode = mode;
  if (mode < 2) {
    p.ni = p.no = mode == 0 ? 128 : 256;
    std::string c = std::to_string(p.ni);
    p.input = read_data("input_14_1_" + c, 16*16*p.ni);
    p.weight = read_data("weight_winograd_" + c + "_" + c, 36*p.ni*p.no);
    p.bias = read_data("bnBias_winograd_" + c, p.no);
    p.scale = read_data("bnScale_winograd_" + c, p.no);
    if (mode == 0) (void)read_data("bias_128", 128); // loaded but unused upstream
  } else {
    int narrow = mode < 4 ? 128 : 256;
    bool reduce = mode % 2 == 0;
    p.ni = reduce ? 4*narrow : narrow;
    p.no = reduce ? narrow : 4*narrow;
    p.input = read_data("input_one_14_1024", 196*p.ni);
    p.weight = read_data("weight_one_1024", p.ni*p.no);
    p.bias = read_data("bnBias_myKernel_one_1024", p.no);
    p.scale = read_data("bnScale_myKernel_one_1024", p.no);
  }
  return p;
}

// Explicit CUDA expressions retain float arithmetic and reduction grouping.
static void bt(const float *d, float *o) {
  o[0] = d[0]*4 - d[2]*5 + d[4];
  o[1] = -d[1]*4 - d[2]*4 + d[3] + d[4];
  o[2] = d[1]*4 - d[2]*4 - d[3] + d[4];
  o[3] = -d[1]*2 - d[2] + d[3]*2 + d[4];
  o[4] = d[1]*2 - d[2] - d[3]*2 + d[4];
  o[5] = d[1]*4 - d[3]*5 + d[5];
}

static void at(const float *d, float *o) {
  o[0] = d[0]+d[1]+d[2]+d[3]+d[4];
  o[1] = d[1]-d[2]+2*d[3]-2*d[4];
  o[2] = d[1]+d[2]+4*d[3]+4*d[4];
  o[3] = d[1]-d[2]+8*d[3]-8*d[4]+d[5];
}

static void winograd(const Parameters &p, Vec &trans, Vec &prod, Vec &out) {
  int c = p.ni;
  // B^T d B, transform-major / tile-major / channel-minor layout.
  for (int tx=0; tx<4; ++tx) for (int ty=0; ty<4; ++ty)
    for (int ch=0; ch<c; ++ch) {
      float d[6][6], tmp[6][6], v[6], t[6];
      for (int x=0; x<6; ++x) for (int y=0; y<6; ++y) {
        int row=4*tx+x, col=4*ty+y;
        // Upstream loads out of bounds in its last tiles. Zero extension
        // defines those reads; the retained 14x14 output needs only 16x16.
        d[x][y] = row<16 && col<16 ? p.input[(row*16+col)*c+ch] : 0;
      }
      for (int y=0; y<6; ++y) {
        for (int x=0; x<6; ++x) v[x]=d[x][y];
        bt(v,t);
        for (int x=0; x<6; ++x) tmp[x][y]=t[x];
      }
      for (int x=0; x<6; ++x) {
        bt(tmp[x],t);
        for (int y=0; y<6; ++y)
          trans[((x*6+y)*16+tx*4+ty)*c+ch]=t[y];
      }
    }
  // Outer products: independent sums of 32 channels, then sum chunks.
  for (int q=0; q<36; ++q) for (int tile=0; tile<16; ++tile)
    for (int oc=0; oc<c; ++oc) {
      float total=0;
      for (int base=0; base<c; base+=32) {
        float sum=0;
        for (int ic=base; ic<base+32; ++ic)
          sum += trans[(q*16+tile)*c+ic]*p.weight[(q*c+ic)*c+oc];
        total += sum;
      }
      prod[(q*16+tile)*c+oc]=total;
    }
  // A^T M A, folded batch normalization, ReLU, padded output.
  for (int tx=0; tx<4; ++tx) for (int ty=0; ty<4; ++ty)
    for (int oc=0; oc<c; ++oc) {
      float tmp[4][6], v[6], t[4];
      for (int y=0; y<6; ++y) {
        for (int x=0; x<6; ++x) v[x]=prod[((x*6+y)*16+tx*4+ty)*c+oc];
        at(v,t);
        for (int x=0; x<4; ++x) tmp[x][y]=t[x];
      }
      for (int x=0; x<4 && tx*4+x<14; ++x) {
        at(tmp[x],t);
        for (int y=0; y<4 && ty*4+y<14; ++y) {
          float res=p.scale[oc]*t[y]+p.bias[oc];
          out[(((tx*4+x+1)*16+ty*4+y+1)*c)+oc]=res>0 ? res : 0;
        }
      }
    }
}

static void pointwise(const Parameters &p, Vec &out) {
  for (int pixel=0; pixel<196; ++pixel) for (int oc=0; oc<p.no; ++oc) {
    float sum=0, correction=0;
    for (int ic=0; ic<p.ni; ++ic) {
      const float x=p.input[pixel*p.ni+ic], w=p.weight[ic*p.no+oc];
      const float product=x*w;
      const float next=sum+product;
      // Same-precision compensation retains cancellation bits. FMA gives
      // the rounded product's residual without promoting the operands.
      correction += std::fabs(sum)>=std::fabs(product) ?
                    (sum-next)+product : (product-next)+sum;
      correction += std::fma(x,w,-product);
      sum=next;
    }
    sum += correction;
    // kernel_256_one_1024 uses local channel for affine parameters.
    int affine=p.mode==5 ? oc%256 : oc;
    float res=std::fma(p.scale[affine],sum,p.bias[affine]);
    out[pixel*p.no+oc]=(p.mode%2==0 && res<=0) ? 0 : res;
  }
}

// Independent oracle: direct spatial convolution with original NCHW weights,
// or double-precision dot products. It never calls either serial kernel.
static bool check(const Parameters &p, const Vec &out) {
  Vec raw;
  if (p.mode<2) {
    std::string c=std::to_string(p.ni);
    raw=read_data("weight_NCHW_"+c+"_"+c, 9*p.ni*p.no);
  }
  double max_error=0, max_ratio=0;
  size_t failed=0, compared=0, legacy_errors=0, default_errors=0;
  for (int y=0; y<14; ++y) for (int x=0; x<14; ++x)
    for (int oc=0; oc<p.no; ++oc) {
      double sum=0;
      if (p.mode<2) {
        for (int ic=0; ic<p.ni; ++ic) for (int ky=0; ky<3; ++ky)
          for (int kx=0; kx<3; ++kx)
            sum += double(p.input[((y+ky)*16+x+kx)*p.ni+ic]) *
                   raw[((oc*p.ni+ic)*3+ky)*3+kx];
      } else {
        for (int ic=0; ic<p.ni; ++ic) {
          double term=double(p.input[(y*14+x)*p.ni+ic])*p.weight[ic*p.no+oc];
          sum += term;
        }
      }
      int a=p.mode==5 ? oc%256 : oc;
      double ref=sum*p.scale[a]+p.bias[a];
      if (p.mode<2 || p.mode%2==0) ref=std::max(0.0,ref);
      size_t idx=p.mode<2 ? ((y+1)*16+x+1)*p.no+oc : (y*14+x)*p.no+oc;
      double err=std::abs(double(out[idx])-ref);
      double tolerance=1e-3*std::max(1.0,std::abs(ref));
      if (err>tolerance) ++default_errors;
      max_error=std::max(max_error,err);
      max_ratio=std::max(max_ratio,err/tolerance);
      if (!std::isfinite(out[idx]) || err>tolerance) ++failed;
      if (err>1e-5) ++legacy_errors;
      ++compared;
    }
  if (p.mode<2) for (int y=0; y<16; ++y) for (int x=0; x<16; ++x)
    if (y==0 || y==15 || x==0 || x==15)
      for (int oc=0; oc<p.no; ++oc) if (out[(y*16+x)*p.no+oc]!=0) ++failed;
  std::printf("Oracle mode %d: checked=%zu max_error=%.9g max_tolerance_ratio=%.9g legacy_1e-5_errors=%zu default_1e-3_errors=%zu failed=%zu %s\n",
              p.mode,compared,max_error,max_ratio,legacy_errors,default_errors,failed,failed ? "FAIL" : "PASS");
  return failed==0;
}

static int integer(const char *s) {
  char *end=nullptr;
  long n=std::strtol(s,&end,10);
  if (!*s || *end || n<0 || n>std::numeric_limits<int>::max())
    throw std::runtime_error("Invalid integer argument");
  return int(n);
}

int main(int argc, char **argv) {
  try {
    if (argc!=3 && !(argc==4 && std::string(argv[3])=="--check")) {
      std::printf("Usage %s <mode> <repeat more than twice> [--check]\n",argv[0]);
      return 1;
    }
    int mode=integer(argv[1]), repeat=integer(argv[2]);
    if (mode>5 || repeat<3) throw std::runtime_error("Require mode 0..5 and repeat > 2");
    double total=0, kernel_total=0;
    Vec result;
    for (int iteration=0; iteration<repeat; ++iteration) {
      Parameters p=load(mode); // file I/O is outside both timers, as upstream
      auto start=Clock::now();
      Vec trans(mode<2 ? 36*16*p.ni : 0,0), prod(trans.size(),0);
      Vec out((mode<2 ? 256 : 196)*p.no,0);
      auto kstart=Clock::now();
      if (mode<2) winograd(p,trans,prod,out); else pointwise(p,out);
      auto kend=Clock::now();
      result=out;
      // Release workspace in the total CPU timing; no verification is timed.
      Vec().swap(trans); Vec().swap(prod); Vec().swap(out);
      auto end=Clock::now();
      if (iteration>1) {
        total+=std::chrono::duration<double,std::micro>(end-start).count();
        kernel_total+=std::chrono::duration<double,std::micro>(kend-kstart).count();
      }
#ifdef DEBUG
      double checksum=0;
      for (float value : result) checksum+=value;
      std::printf("Check sum: %lf\n",checksum);
#endif
      if (argc==4 && iteration==repeat-1 && !check(p,result)) return 2;
    }
    if (const char *path=std::getenv("RESNET_OUTPUT")) {
      std::ofstream f(path,std::ios::binary);
      if (!f.write(reinterpret_cast<const char *>(result.data()),result.size()*sizeof(float)))
        throw std::runtime_error("Cannot write output dump");
    }
    std::printf("Case %d: Average CPU execution time: [%lf us]\n",mode,total/(repeat-2));
    std::printf("        Average kernel time: [%lf us]\n",kernel_total/(repeat-2));
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr,"resnet-kernels-serial: %s\n",e.what());
    return 1;
  }
}
