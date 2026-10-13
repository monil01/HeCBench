#ifndef TGVNN_SERIAL_SPECTRAL_H
#define TGVNN_SERIAL_SPECTRAL_H
#include <vector>
#include <complex>
#include <stdexcept>

// Mixed-radix scalar Cooley-Tukey; prime lengths use a direct DFT.
// Float arithmetic and unnormalized signs match C2C FFT semantics.
static void fft_line(std::vector<std::complex<float>>& a, int sign) {
  size_t n=a.size();
  if(n<=1) return;
  // Scalar radix-2 butterflies for the original 128x128 dataset.
  if((n&(n-1))==0) {
    for(size_t i=1,j=0;i<n;++i) {
      size_t bit=n>>1;
      for(;j&bit;bit>>=1) j^=bit;
      j^=bit;
      if(i<j) std::swap(a[i],a[j]);
    }
    for(size_t len=2;len<=n;len*=2) {
      double theta=sign*2*3.14159265358979323846/double(len);
      std::complex<float> step(float(cos(theta)),float(sin(theta)));
      for(size_t i=0;i<n;i+=len) {
        std::complex<float> phase(1,0);
        for(size_t j=0;j<len/2;++j) {
          auto x=a[i+j], y=phase*a[i+j+len/2];
          a[i+j]=x+y; a[i+j+len/2]=x-y;
          phase*=step;
        }
      }
    }
    return;
  }
  size_t p=2;
  while(p<n && n%p) ++p;
  size_t m=n/p;
  std::vector<std::complex<float>> b(n), part(m);
  for(size_t j=0;j<p;++j) {
    for(size_t k=0;k<m;++k) part[k]=a[j+p*k];
    fft_line(part,sign);
    for(size_t k=0;k<m;++k) b[j*m+k]=part[k];
  }
  const double pi=3.14159265358979323846;
  for(size_t k=0;k<n;++k) {
    std::complex<float> sum(0,0);
    for(size_t j=0;j<p;++j) {
      double angle=sign*2*pi*double(j)*double(k)/double(n);
      sum+=b[j*m+k%m]*std::complex<float>(float(cos(angle)),float(sin(angle)));
    }
    a[k]=sum;
  }
}
static size_t fft_batch=0;
static void fft2_init(int, int, int ndyn) { fft_batch=ndyn; }
static void fft2(float2 *out, const float2 *in, size_t rows,size_t cols,int sign) {
  // NULL embedding arrays disable the supplied advanced cuFFT strides;
  // batches are contiguous {cols,rows} spatial planes.
  std::vector<std::complex<float>> plane(rows*cols), line;
  for(size_t t=0;t<fft_batch;++t) {
    for(size_t k=0;k<rows*cols;++k) plane[k]={in[t*rows*cols+k].x,in[t*rows*cols+k].y};
    line.resize(rows);
    for(size_t c=0;c<cols;++c) {
      for(size_t r=0;r<rows;++r) line[r]=plane[c*rows+r];
      fft_line(line,sign);
      for(size_t r=0;r<rows;++r) plane[c*rows+r]=line[r];
    }
    line.resize(cols);
    for(size_t r=0;r<rows;++r) {
      for(size_t c=0;c<cols;++c) line[c]=plane[c*rows+r];
      fft_line(line,sign);
      for(size_t c=0;c<cols;++c) plane[c*rows+r]=line[c];
    }
    for(size_t k=0;k<rows*cols;++k) out[t*rows*cols+k]={plane[k].real(),plane[k].imag()};
  }
}
static void forward(float2 *out,float2 *in,float2 *mask,size_t n,size_t rows,size_t cols) {
  fft2(out,in,rows,cols,-1);
  scaledata(out,n,1.f/sqrtf(rows*cols));
  arraydot(out,out,mask,n);
}
static void backward(float2 *out,float2 *in,float2 *mask,size_t n,size_t rows,size_t cols) {
  std::vector<float2> tmp(in,in+n);
  arraydot(tmp.data(),tmp.data(),mask,n);
  fft2(out,tmp.data(),rows,cols,1);
  scaledata(out,n,1.f/sqrtf(rows*cols));
}

// Spectral functional calculus gives exactly U max(S-beta,0) V^H:
// A V diag(max(1-beta/sqrt(lambda),0)) V^H, lambda=eig(A^H A).
// Double work arrays avoid squaring float conditioning errors. The benchmark
// arrays, parameters, shrink threshold, and returned reconstruction stay float.
static void nuclear_shrink(float2 *a,size_t m,size_t n,float beta) {
  using Z=std::complex<double>;
  std::vector<Z> h(n*n), v(n*n), transform(n*n), row(n);
  for(size_t p=0;p<n;++p) {
    v[p*n+p]=1.;
    for(size_t q=p;q<n;++q) {
      Z sum=0;
      for(size_t k=0;k<m;++k)
        sum+=std::conj(Z(a[k+p*m].x,a[k+p*m].y))*Z(a[k+q*m].x,a[k+q*m].y);
      h[p*n+q]=sum; h[q*n+p]=std::conj(sum);
    }
  }
  bool converged=false;
  for(size_t sweep=0;sweep<100;++sweep) {
    double off=0, diag=0;
    for(size_t p=0;p<n;++p) diag=std::max(diag,std::abs(h[p*n+p].real()));
    for(size_t p=0;p<n;++p) for(size_t q=p+1;q<n;++q) {
      Z g=h[p*n+q]; double mag=std::abs(g);
      off=std::max(off,mag);
      if(mag<=1e-13*std::max(1.,diag)) continue;
      double tau=(h[q*n+q].real()-h[p*n+p].real())/(2*mag);
      double t=std::copysign(1.,tau)/(std::abs(tau)+std::hypot(1.,tau));
      double c=1/std::sqrt(1+t*t), s=t*c;
      Z phase=g/mag;
      // Right multiply by the unitary plane rotation, then left by its adjoint.
      for(size_t k=0;k<n;++k) {
        Z x=h[k*n+p],y=h[k*n+q];
        h[k*n+p]=c*x-s*std::conj(phase)*y;
        h[k*n+q]=s*phase*x+c*y;
        x=v[k*n+p]; y=v[k*n+q];
        v[k*n+p]=c*x-s*std::conj(phase)*y;
        v[k*n+q]=s*phase*x+c*y;
      }
      for(size_t k=0;k<n;++k) {
        Z x=h[p*n+k],y=h[q*n+k];
        h[p*n+k]=c*x-s*phase*y;
        h[q*n+k]=s*std::conj(phase)*x+c*y;
      }
      h[p*n+q]=0.; h[q*n+p]=0.;
    }
    if(off<=1e-13*std::max(1.,diag)) { converged=true; break; }
  }
  if(!converged) throw std::runtime_error("Hermitian eigensolver did not converge");
  for(size_t p=0;p<n;++p) for(size_t q=0;q<n;++q) {
    Z sum=0;
    for(size_t j=0;j<n;++j) {
      // Match the source float singular-value shrink operation.
      float sv=float(std::sqrt(std::max(0.,h[j*n+j].real())));
      float f=sv>0 ? fmaxf(sv-beta,0.f)/sv : 0.f;
      sum+=v[p*n+j]*double(f)*std::conj(v[q*n+j]);
    }
    transform[p*n+q]=sum;
  }
  for(size_t k=0;k<m;++k) {
    for(size_t p=0;p<n;++p) row[p]=Z(a[k+p*m].x,a[k+p*m].y);
    for(size_t q=0;q<n;++q) {
      Z sum=0;
      for(size_t p=0;p<n;++p) sum+=row[p]*transform[p*n+q];
      a[k+q*m]={float(sum.real()),float(sum.imag())};
    }
  }
}
#endif
