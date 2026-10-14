#define DWCONV1D_TEST
#include "main.cpp"

static double loss(const std::vector<float>& w, const std::vector<float>& k,
                   int B, int C, int T, double eps) {
  // Explicit left padding and cross-correlation, separate from oracle scatter.
  double result = 0;
  for (int b = 0; b < B; ++b) for (int c = 0; c < C; ++c) {
    std::vector<double> padded(2*T-1, 0.0);
    for (int u = 0; u < T; ++u) padded[T-1+u] = k[(b*C+c)*T+u];
    for (int t = 0; t < T; ++t) {
      double v = eps;
      for (int q = 0; q < T; ++q) v += double(w[c*T+q])*padded[t+q];
      result += v*v-std::tanh(v);
    }
  }
  return result;
}

int main(int argc, char** argv) {
  FILE* fixture=nullptr;
  if (argc==3 && std::strcmp(argv[1],"--torch-fixture")==0) {
    fixture=std::fopen(argv[2],"wb");
    if (!fixture) return 2;
  } else if (argc!=1) return 2;
  bool ok = toy_check();
  // T=1 boundary, toy odd tail, CUDA four-lane tails and multiple batches.
  const int shapes[][3] = {{1,1,1}, {3,5,11}, {8,2,4}, {8,3,12}, {2,2,7}};
  for (const auto& shape : shapes) {
    int B=shape[0], C=shape[1], T=shape[2];
    std::vector<float> w(C*T), k(B*C*T), y(k.size()), dw, dk;
    // Binary fractions include negatives and zeros without RNG differences.
    for (size_t i=0; i<w.size(); ++i) w[i] = (int(i%7)-3)*.125f;
    for (size_t i=0; i<k.size(); ++i) k[i] = (int(i%9)-4)*.0625f;
    const float eps = -.125f;
    naive(w,k,y,B,C,T,eps);
    backward(w,k,y,B,C,T,dw,dk);
    std::vector<double> ry,rw,rk;
    oracle(w,k,B,C,T,eps,ry,rw,rk);
    std::vector<float> sy,sw,sk;
    float source_loss;
    source_fp32(w,k,B,C,T,eps,sy,sw,sk,source_loss);
    std::printf("Accuracy B=%d C=%d T=%d\n",B,C,T);
    ok = compare_fp32("fwd source FP32",sy,y) && ok;
    ok = compare_fp32("bwd gradW source FP32",sw,dw) && ok;
    ok = compare_fp32("bwd gradK source FP32",sk,dk) && ok;
    ok = (loss_value(y)==source_loss) && ok;
    if (fixture) {
      std::fwrite(shape,sizeof(int),3,fixture);
      std::fwrite(&eps,sizeof(float),1,fixture);
      for (const auto* values : {&w,&k,&y,&dw,&dk})
        std::fwrite(values->data(),sizeof(float),values->size(),fixture);
      const float scalar_loss=loss_value(y);
      std::fwrite(&scalar_loss,sizeof(float),1,fixture);
    }
    compare("diagnostic fwd vs double",ry,y);
    compare("diagnostic gradW vs double",rw,dw);
    compare("diagnostic gradK vs double",rk,dk);
    std::printf("Diagnostic FP32 loss vs double: abs error %.9g\n",
                std::fabs(double(loss_value(y))-loss(w,k,B,C,T,eps)));
    // Every kernel/input coordinate: centered difference of independent loss.
    const float step = 1.f/1024;
    double worst = 0;
    for (int which=0; which<2; ++which) {
      auto& values = which ? k : w;
      const auto& gradient = which ? dk : dw;
      for (size_t i=0; i<values.size(); ++i) {
        const float saved=values[i];
        values[i]=saved+step; double plus=loss(w,k,B,C,T,eps);
        values[i]=saved-step; double minus=loss(w,k,B,C,T,eps);
        values[i]=saved;
        double fd=(plus-minus)/(2*step);
        double error=std::fabs(fd-gradient[i]);
        worst=std::fmax(worst,error);
        // Difference truncation allowance independent of allclose comparison.
        if (error > 2e-6*std::fmax(1.,std::fabs(fd))) ok=false;
      }
    }
    std::printf("All-coordinate finite differences: max error %.9g\n",worst);
  }
  // Verify comparison rejects corruption and nonfinite values.
  std::vector<double> reference{1.};
  std::vector<float> broken{2.f};
  ok = !compare("intentional corruption",reference,broken) && ok;
  broken[0]=NAN;
  ok = !compare("intentional NaN",reference,broken) && ok;
  std::puts(ok ? "PASS" : "FAIL");
  if (fixture && std::fclose(fixture)!=0) return 2;
  return ok ? 0 : 1;
}
