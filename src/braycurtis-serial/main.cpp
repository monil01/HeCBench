// Host translation of torchpairwise's Bray-Curtis operator; see LICENSE.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static double distance(const double* a, const double* b, int dim, bool single) {
  if (single) {
    float num = 0, den = 0;
    for (int k = 0; k < dim; ++k) {
      num += std::fabs(static_cast<float>(a[k])-static_cast<float>(b[k]));
      den += std::fabs(static_cast<float>(a[k])+static_cast<float>(b[k]));
    }
    return num / den;
  }
  double num = 0, den = 0;
  for (int k = 0; k < dim; ++k) { num += std::fabs(a[k]-b[k]); den += std::fabs(a[k]+b[k]); }
  return num / den;
}

static double reference(const double* a, const double* b, int dim) {
  // Independent widened sum in reverse order, followed by one division.
  long double num = 0, den = 0;
  for (int k = dim; k-- > 0;) {
    num += std::abs(static_cast<long double>(a[k])-b[k]);
    den += std::abs(static_cast<long double>(a[k])+b[k]);
  }
  return static_cast<double>(num/den);
}

static double sign(double x) { return (x > 0) - (x < 0); }

static void backward(const std::vector<double>& a, const std::vector<double>& b,
                     std::vector<double>& ga, std::vector<double>& gb,
                     int batches, int n, int m, int dim, const std::vector<double>& grad) {
  std::fill(ga.begin(), ga.end(), 0.);
  std::fill(gb.begin(), gb.end(), 0.);
  for (int batch = 0; batch < batches; ++batch) for (int i = 0; i < n; ++i) for (int j = 0; j < m; ++j) {
    const size_t ai = static_cast<size_t>(batch*n+i)*dim, bi = static_cast<size_t>(batch*m+j)*dim;
    double num = 0, den = 0;
    for (int k = 0; k < dim; ++k) { num += std::abs(a[ai+k]-b[bi+k]); den += std::abs(a[ai+k]+b[bi+k]); }
    const double g = grad[(batch*n+i)*m+j];
    for (int k = 0; k < dim; ++k) {
      const double delta = sign(a[ai+k]-b[bi+k])/den, norm = sign(a[ai+k]+b[bi+k])*num/den/den;
      ga[ai+k] += g*(delta-norm);
      gb[bi+k] += g*(-delta-norm);
    }
  }
}

static double objective(const std::vector<double>& a, const std::vector<double>& b,
                        int batches, int n, int m, int dim, const std::vector<double>& grad) {
  double total = 0;
  for (int batch = 0; batch < batches; ++batch) for (int i = 0; i < n; ++i) for (int j = 0; j < m; ++j)
    total += grad[(batch*n+i)*m+j]*distance(a.data()+(batch*n+i)*dim,b.data()+(batch*m+j)*dim,dim,false);
  return total;
}

static bool gradient_check(int batches, int n, int m) {
  const int dim = 2;
  std::vector<double> a(batches*n*dim), b(batches*m*dim), ga(a.size()), gb(b.size()), grad(batches*n*m);
  for (size_t i = 0; i < a.size(); ++i) a[i] = .1 + .03*i;
  for (size_t i = 0; i < b.size(); ++i) b[i] = .6 + .02*i;
  for (size_t i = 0; i < grad.size(); ++i) grad[i] = .2 + .1*i;
  backward(a,b,ga,gb,batches,n,m,dim,grad);
  for (int side = 0; side < 2; ++side) {
    auto& x = side ? b : a; const auto& g = side ? gb : ga;
    for (size_t i = 0; i < x.size(); ++i) {
      const double old = x[i], step = 1e-6;
      x[i] = old + step; const double plus = objective(a,b,batches,n,m,dim,grad);
      x[i] = old - step; const double minus = objective(a,b,batches,n,m,dim,grad);
      x[i] = old;
      if (std::abs((plus-minus)/(2*step)-g[i]) > 1e-7) return false;
    }
  }
  return true;
}

static bool run_case(bool batched, bool single, bool smoke) {
  const int batches = batched ? (smoke ? 2 : 8) : 1;
  const int n = smoke ? 7 : (batched ? 1000 : 2000), m = smoke ? 9 : (batched ? 2500 : 5000), dim = smoke ? 13 : 768;
  std::vector<double> a(static_cast<size_t>(batches)*n*dim), b(static_cast<size_t>(batches)*m*dim);
  std::mt19937 gen(0); std::uniform_real_distribution<double> uniform(0.,1.);
  for (auto* values : {&a,&b}) for (auto& x : *values) { x = uniform(gen); if (single) x = static_cast<float>(x); }
  std::printf("Compute %s braycurtis distance with data type torch.float%d\n",batched ? "batched" : "unbatched",single ? 32 : 64);
  std::fflush(stdout);
  std::vector<double> out(static_cast<size_t>(batches)*n*m);
  const auto start = std::chrono::steady_clock::now();
  for (int batch = 0; batch < batches; ++batch) for (int i = 0; i < n; ++i) for (int j = 0; j < m; ++j)
    out[(batch*n+i)*m+j] = distance(a.data()+(batch*n+i)*dim,b.data()+(batch*m+j)*dim,dim,single);
  const double ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
  double error = 0;
  for (int batch = 0; batch < batches; ++batch) for (int i = 0; i < n; ++i) for (int j = 0; j < m; ++j) {
    const double ref = reference(a.data()+(batch*n+i)*dim,b.data()+(batch*m+j)*dim,dim);
    const double value = out[(batch*n+i)*m+j];
    if (!std::isfinite(value)) return false;
    error = std::max(error,std::abs(value-ref));
  }
  std::printf("Average execution time of braycurtis forward: %f (ms)\nThe maximum difference is %.9g\n",ms,error);
  return error < (single ? 1e-5 : 1e-12);
}

int main(int argc, char** argv) {
  const bool check = argc == 2 && std::strcmp(argv[1],"--check") == 0;
  const bool smoke = argc == 2 && std::strcmp(argv[1],"--smoke") == 0;
  if (argc > 2 || (argc == 2 && !check && !smoke)) return 1;
  bool ok = gradient_check(1,2,2); std::printf("grad_correct: %s\n",ok ? "True" : "False");
  const bool batchgrad = gradient_check(2,1,1); std::printf("grad_correct: %s\n",batchgrad ? "True" : "False"); ok = ok && batchgrad;
  if (check) {
    const double a[] = {1.,2.}, b[] = {3.,4.}, zero[] = {0.,0.};
    ok = ok && distance(a,b,2,false) == .4 && distance(a,a,2,true) == 0. && std::isnan(distance(zero,zero,2,false));
  } else for (bool batched : {false,true}) for (bool single : {true,false}) ok = run_case(batched,single,smoke) && ok;
  std::puts(ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
