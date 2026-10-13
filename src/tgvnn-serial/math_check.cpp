// Independent direct DFT and closed-form singular-shrink checks.
#define main tgvnn_original_main
#include "main.cpp"
#undef main
#include <iostream>
static size_t checks=0;
static double worst=0;
static void check(float2 a,std::complex<double> b) {
  double err=std::abs(std::complex<double>(a.x,a.y)-b)/std::max(1.,std::abs(b));
  worst=std::max(worst,err); ++checks;
  if(!std::isfinite(err)||err>1e-3) throw std::runtime_error("math accuracy FAIL");
}
int main() {
  const double pi=acos(-1.);
  for(size_t rows: {size_t(3),size_t(4),size_t(8),size_t(128)})
    for(size_t cols: {size_t(3),size_t(5)})
      for(int sign: {-1,1}) {
        size_t nt=3,n=rows*cols*nt;
        std::vector<float2> a(n),out(n);
        for(size_t k=0;k<n;++k) a[k]={float(sin(double(k))),float(cos(double(k*3)))};
        fft2_init(rows,cols,nt);
        if(sign==1) { out=a; fft2(out.data(),out.data(),rows,cols,sign); }
        else fft2(out.data(),a.data(),rows,cols,sign);
        for(size_t t=0;t<nt;++t) for(size_t c=0;c<cols;++c) for(size_t r=0;r<rows;++r) {
          std::complex<double> sum=0;
          for(size_t y=0;y<cols;++y) for(size_t x=0;x<rows;++x) {
            auto z=a[t*rows*cols+y*rows+x];
            double theta=sign*2*pi*(double(r*x)/rows+double(c*y)/cols);
            sum+=std::complex<double>(z.x,z.y)*std::polar(1.,theta);
          }
          size_t k=t*rows*cols+c*rows+r;
          check(out[k],sum);
        }
      }
  // Diagonal singular values with arbitrary complex phases, rank deficiency,
  // rectangular orientations and threshold exactly at a singular value.
  for(size_t m: {size_t(3),size_t(5)}) for(size_t n: {size_t(2),size_t(4)})
    for(float beta: {0.f,.5f,1.f,10.f}) {
      std::vector<float2> a(m*n); std::vector<std::complex<double>> expected(m*n);
      for(size_t j=0;j<std::min(m,n);++j) {
        float sv=j==0 ? 0.f : float(j)*.5f;
        std::complex<double> phase=std::polar(1.,.43*double(j));
        a[j+j*m]={float(sv*phase.real()),float(sv*phase.imag())};
        expected[j+j*m]=std::max(0.,double(sv-beta))*phase;
      }
      nuclear_shrink(a.data(),m,n,beta);
      for(size_t k=0;k<m*n;++k) check(a[k],expected[k]);
    }
  // Nonorthogonal, complex rank-one matrices have one singular value ||u||||v||.
  for(float beta: {0.f,.5f,2.f,100.f}) {
    size_t m=5,n=4;
    std::vector<std::complex<double>> u(m),v(n),expected(m*n);
    double un=0,vn=0;
    for(size_t i=0;i<m;++i) { u[i]={.2*double(i+1),-.3*double(i)}; un+=std::norm(u[i]); }
    for(size_t i=0;i<n;++i) { v[i]={-.4*double(i),.1*double(i+1)}; vn+=std::norm(v[i]); }
    double scale=std::max(0.,1-double(beta)/sqrt(un*vn));
    std::vector<float2> a(m*n);
    for(size_t j=0;j<n;++j) for(size_t i=0;i<m;++i) {
      auto z=u[i]*std::conj(v[j]); a[i+j*m]={float(z.real()),float(z.imag())};
      expected[i+j*m]=scale*z;
    }
    nuclear_shrink(a.data(),m,n,beta);
    for(size_t k=0;k<m*n;++k) check(a[k],expected[k]);
  }
  std::cout<<"PASS direct-DFT and analytic nuclear-shrink: "<<checks
           <<" complex checks; max scaled error "<<worst<<"; tolerance 1e-3\n";
}
