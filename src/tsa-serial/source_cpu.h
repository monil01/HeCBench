#ifndef TSA_SOURCE_CPU_H
#define TSA_SOURCE_CPU_H
#include <complex>
#include <cmath>
// Diagnostic-only CPU lowering of original CUDA per-pair body and global
// checkerboard coordinates. It never calls production kernel/helper/reference.
static void source_init_float(float *p_real, float *p_imag, int width, int height) {
  using T=float;
  double s = 64.0;
  for (int j = 1; j <= height; j++) {
    for (int i = 1; i <= width; i++) {
      // p(i,j)=exp(-((i-180.)**2+(j-300.)**2)/(2*s**2))*exp(im*0.4*(i+j-480.))
      std::complex<T> tmp = std::complex<T>(
        exp(-(pow(i - 180.0, 2.0) + pow(j - 300.0, 2.0)) / (2.0 * pow(s, 2.0))), 0.0) *
        exp(std::complex<T>(0.0, 0.4 * (i + j - 480.0)));

      p_real[(j-1) * width + i-1] = real(tmp);
      p_imag[(j-1) * width + i-1] = imag(tmp);
    }
  }
}
static void source_step_float(float *r, float *im, float a, float b, int width, int height) {
  // Device parity: margins3/4 and even10x(88 or24) inner extents => global
  // black points have (x+y)%2==0. Same12344321 barriers, untiled traversal.
  const int horizontal[8]={0,1,0,1,1,0,1,0};
  const int backwards[8]={0,0,1,1,1,1,0,0};
  for (int phase=0; phase<8; ++phase)
    for (int y=0; y<height; ++y) for (int x=y%2; x<width; x+=2) {
      int px=x+(horizontal[phase] ? 1-2*backwards[phase] : 0);
      int py=y+(horizontal[phase] ? 0 : 1-2*backwards[phase]);
      if (px<0 || px>=width || py<0 || py>=height) continue;
      int idx=y*width+x, peer=py*width+px;
      float cell_r=r[idx], cell_i=im[idx];
      float peer_r=r[peer], peer_i=im[peer];
      // Literal trotter_*_pair arithmetic, source T temporaries and order:
      r[peer] = a * peer_r - b * cell_i;
      im[peer] = a * peer_i + b * cell_r;
      cell_r = a * cell_r - b * peer_i;
      cell_i = a * cell_i + b * peer_r;
      r[idx]=cell_r; im[idx]=cell_i;
    }
}
static void source_init_double(double *p_real, double *p_imag, int width, int height) {
  using T=double;
  double s = 64.0;
  for (int j = 1; j <= height; j++) {
    for (int i = 1; i <= width; i++) {
      // p(i,j)=exp(-((i-180.)**2+(j-300.)**2)/(2*s**2))*exp(im*0.4*(i+j-480.))
      std::complex<T> tmp = std::complex<T>(
        exp(-(pow(i - 180.0, 2.0) + pow(j - 300.0, 2.0)) / (2.0 * pow(s, 2.0))), 0.0) *
        exp(std::complex<T>(0.0, 0.4 * (i + j - 480.0)));

      p_real[(j-1) * width + i-1] = real(tmp);
      p_imag[(j-1) * width + i-1] = imag(tmp);
    }
  }
}
static void source_step_double(double *r, double *im, double a, double b, int width, int height) {
  // Device parity: margins3/4 and even10x(88 or24) inner extents => global
  // black points have (x+y)%2==0. Same12344321 barriers, untiled traversal.
  const int horizontal[8]={0,1,0,1,1,0,1,0};
  const int backwards[8]={0,0,1,1,1,1,0,0};
  for (int phase=0; phase<8; ++phase)
    for (int y=0; y<height; ++y) for (int x=y%2; x<width; x+=2) {
      int px=x+(horizontal[phase] ? 1-2*backwards[phase] : 0);
      int py=y+(horizontal[phase] ? 0 : 1-2*backwards[phase]);
      if (px<0 || px>=width || py<0 || py>=height) continue;
      int idx=y*width+x, peer=py*width+px;
      double cell_r=r[idx], cell_i=im[idx];
      double peer_r=r[peer], peer_i=im[peer];
      // Literal trotter_*_pair arithmetic, source T temporaries and order:
      r[peer] = a * peer_r - b * cell_i;
      im[peer] = a * peer_i + b * cell_r;
      cell_r = a * cell_r - b * peer_i;
      cell_i = a * cell_i + b * peer_r;
      r[idx]=cell_r; im[idx]=cell_i;
    }
}
#endif
