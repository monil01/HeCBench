#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include "kernels.cpp"
extern "C" void fwtCPU(float *, float *, int);
extern "C" void slowWTcpu(float *, float *, int);
extern "C" void dyadicConvolutionCPU(float *, float *, float *, int, int);

static unsigned long long compared = 0;
static double norm(const float *actual, const float *expected, int count) {
  double error = 0, energy = 0;
  for (int i = 0; i < count; ++i) {
    if (!std::isfinite(actual[i]) || !std::isfinite(expected[i])) return INFINITY;
    double delta = (double)actual[i] - expected[i];
    error += delta * delta; energy += (double)expected[i] * expected[i];
  }
  compared += count;
  return energy ? std::sqrt(error / energy) : (error == 0 ? 0 : INFINITY);
}
// Definition of naturally ordered Walsh matrix, independent of radix kernels.
static void matrix(float *out, const float *in, int n) {
  for (int row = 0; row < n; ++row) {
    long double sum = 0;
    for (int col = 0; col < n; ++col) {
      unsigned intersection = row & col;
      bool negative = false;
      while (intersection) { negative = !negative; intersection &= intersection - 1; }
      sum += negative ? -(long double)in[col] : (long double)in[col];
    }
    out[row] = (float)sum;
  }
}
// Independent XOR convolution: reverse summation, widened PRODUCT and accumulator.
// This is oracle-only; production/reference helpers retain original precision.
static void xor_convolution(float *out, const float *data, const float *kernel,
                            int n, int k) {
  for (int i = 0; i < n; ++i) {
    long double sum = 0;
    for (int j = k - 1; j >= 0; --j)
      sum += (long double)data[i ^ j] * (long double)kernel[j];
    out[i] = (float)sum;
  }
}
static bool transforms() {
  for (int exponent = 0; exponent <= 15; ++exponent) {
    const int n = 1 << exponent, batches = 3;
    for (int pattern = 0; pattern < 4; ++pattern) {
      std::vector<float> input(n*batches), result(n*batches+2, -919.f), expected(n*batches), slow(n);
      for (int batch = 0; batch < batches; ++batch)
        for (int i = 0; i < n; ++i) {
          float value = 0;
          if (pattern == 0) value = ((i*29+batch*17)%67 - 33) * 0.125f;
          if (pattern == 1 && i == n-1-batch%n) value = (batch+1)*0.5f;
          if (pattern == 2) value = (batch-1)*0.25f;
          input[batch*n+i] = value;
        }
      std::memcpy(result.data()+1,input.data(),input.size()*sizeof(float));
      fwtBatchGPU(result.data()+1,batches,exponent);
      if (result.front()!=-919.f || result.back()!=-919.f) return false;
      for (int batch=0;batch<batches;++batch) {
        if (exponent <= 9) {
          matrix(expected.data()+batch*n,input.data()+batch*n,n);
          slowWTcpu(slow.data(),input.data()+batch*n,exponent);
          if (norm(slow.data(),expected.data()+batch*n,n)!=0) return false;
        } else fwtCPU(expected.data()+batch*n,input.data()+batch*n,exponent);
      }
      // Binary rationals chosen to make ALL sums exactly representable in FP32.
      if (norm(result.data()+1,expected.data(),n*batches)!=0) return false;
      fwtBatchGPU(result.data()+1,batches,exponent);
      for (int i=0;i<n*batches;++i) expected[i]=input[i]*n;
      if (norm(result.data()+1,expected.data(),n*batches)!=0) return false;
    }
  }
  printf("PASS Walsh matrix/source CPU, impulses/signed/zero/constants, batch isolation, boundaries, all odd/even exponents0..15 and inverse identity\n");
  return true;
}
static bool convolutions() {
  for (int exponent=0;exponent<=13;++exponent) {
    int n=1<<exponent, ke=exponent<5?exponent:5, k=1<<ke;
    std::vector<float> data(n), kernel(k), a(n), b(n), source(n), expected(n);
    for (int i=0;i<n;++i) data[i]=((i*31)%43-21)*0.125f;
    for (int i=0;i<k;++i) kernel[i]=((i*13)%19-9)*0.125f;
    for (int repeat=0;repeat<3;++repeat) {
      a=data; b.assign(n,0.f); std::memcpy(b.data(),kernel.data(),k*sizeof(float));
      fwtBatchGPU(a.data(),1,exponent); fwtBatchGPU(b.data(),1,exponent);
      modulateGPU(a.data(),b.data(),n); fwtBatchGPU(a.data(),1,exponent);
      xor_convolution(expected.data(),data.data(),kernel.data(),n,k);
      dyadicConvolutionCPU(source.data(),data.data(),kernel.data(),exponent,ke);
      if (norm(source.data(),expected.data(),n)!=0 || norm(a.data(),expected.data(),n)!=0) return false;
    }
  }
  // Non power-of-two modulation tail: verify all products and grouping, guards.
  const int n=1031;
  std::vector<float> a(n+2,-313.f),b(n),expected(n);
  for (int i=0;i<n;++i) { a[i+1]=(i%71-35)*0.13f; b[i]=(i%41-20)*0.17f;
    expected[i]=a[i+1]*(b[i]*(1.0f/(float)n)); }
  modulateGPU(a.data()+1,b.data(),n);
  if (a.front()!=-313.f || a.back()!=-313.f || norm(a.data()+1,expected.data(),n)!=0) return false;
  std::vector<float> good(17,2.f), bad=good;
  bad[16]+=1.f;
  if (norm(bad.data(),good.data(),17)<1e-6) return false;
  bad[16]=NAN;
  if (norm(bad.data(),good.data(),17)<1e-6) return false;
  printf("PASS independent XOR/source dyadic convolution, fresh repeats, normalization/tail1031, corruption/NaN rejection, strict L2<1e-6\n");
  return true;
}
static int full_source() {
  const int e=23,n=1<<e,ke=7,k=1<<ke;
  std::vector<float> kernel(k),data(n),a(n),b(n),expected(n);
  srand(123);
  for (int i=0;i<k;++i) kernel[i]=(float)rand()/(float)RAND_MAX;
  for (int i=0;i<n;++i) data[i]=(float)rand()/(float)RAND_MAX;
  a=data; fwtBatchGPU(a.data(),1,e); fwtCPU(expected.data(),data.data(),e);
  double transform_error=norm(a.data(),expected.data(),n);
  if (!(transform_error<1e-6)) return 1;
  b.assign(n,0.f); std::memcpy(b.data(),kernel.data(),k*sizeof(float));
  fwtBatchGPU(b.data(),1,e); modulateGPU(a.data(),b.data(),n); fwtBatchGPU(a.data(),1,e);
  dyadicConvolutionCPU(expected.data(),data.data(),kernel.data(),e,ke);
  double source_error=norm(a.data(),expected.data(),n);
  xor_convolution(b.data(),data.data(),kernel.data(),n,k);
  double independent_error=norm(a.data(),b.data(),n),helper_error=norm(expected.data(),b.data(),n);
  printf("Full shape all%d outputs: source_transform_L2=%E source_convolution_L2=%E independent_XOR_L2=%E source_helper_vs_XOR_L2=%E\n",n,transform_error,source_error,independent_error,helper_error);
  bool pass=source_error<1e-6 && independent_error<1e-6 && helper_error<1e-6;
  printf(pass?"PASS full original shape source CPU and independent XOR mathematics\n":"FAIL full original shape\n");
  return pass?0:1;
}
int main(int argc,char **argv) {
  if (argc==2 && std::strcmp(argv[1],"--full-source")==0) return full_source();
  if (!transforms() || !convolutions()) return 1;
  printf("PASS independent FWT accuracy: compared=%llu\n",compared);
  return 0;
}
