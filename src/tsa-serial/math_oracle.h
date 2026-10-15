#ifndef TSA_MATH_ORACLE_H
#define TSA_MATH_ORACLE_H
#include <complex>
#include <vector>
#include <cmath>

// Independent dense-position matrix action, not in-place black/peer updates.
// Every site reads only the previous whole field. Involution maps both black
// and red endpoints; no production indexing, local memory or helper calls.
static void math_step(std::vector<std::complex<long double>> &state,
                      int width, int height, long double a, long double b) {
  std::vector<std::complex<long double>> next(state.size());
  const int axes[8]={1,0,1,0,0,1,0,1};
  const int signs[8]={1,1,-1,-1,-1,-1,1,1};
  for (int phase=0; phase<8; ++phase) {
    for (int pos=0; pos<width*height; ++pos) {
      int row=pos/width, col=pos%width;
      int delta=((row+col)%2 ? -1 : 1)*signs[phase];
      int mate_row=row+(axes[phase] ? delta : 0);
      int mate_col=col+(axes[phase] ? 0 : delta);
      if (mate_row<0 || mate_row>=height || mate_col<0 || mate_col>=width)
        next[pos]=state[pos];
      else
        next[pos]=std::complex<long double>(a,0)*state[pos]+
                  std::complex<long double>(0,b)*state[mate_row*width+mate_col];
    }
    state.swap(next);
  }
}

static std::vector<std::complex<long double>> math_gaussian(int width, int height) {
  std::vector<std::complex<long double>> result((size_t)width*height);
  for (int y=0; y<height; ++y) for (int x=0; x<width; ++x) {
    long double dx=x+1-180.L, dy=y+1-300.L;
    long double amplitude=expl(-(dx*dx+dy*dy)/8192.L);
    long double phase=0.4L*(x+y+2-480.L);
    result[(size_t)y*width+x]={amplitude*cosl(phase),amplitude*sinl(phase)};
  }
  return result;
}
#endif
