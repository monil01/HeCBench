#include <cmath>
#include "kernel.h"
Parameters parameters(unsigned int height,unsigned int width,unsigned int par_T,double par_L,double theta) {
  const double sx = (double)par_T / (2.0 * std::sqrt(2.0 * std::log(2.0)));
  const double sy = par_L * sx;
  const double sx_2 = sx * sx;
  const double sy_2 = sy * sy;
  const double fx = 1.0 / (double)par_T;
  const double ctheta = std::cos(theta);
  const double stheta = std::sin(theta);
  const double center_y = (double)height / 2.0;
  const double center_x = (double)width / 2.0;
  const double scale = 1.0 / (2.0 * M_PI * sx * sy);
  return {sx,sy,sx_2,sy_2,fx,ctheta,stheta,center_y,center_x,scale};
}
void gabor_step(unsigned int height,unsigned int width,const Parameters& p,double* gabor_spatial) {
  const double center_y=p.center_y,center_x=p.center_x,ctheta=p.ctheta,stheta=p.stheta;
  const double scale=p.scale,sx_2=p.sx_2,sy_2=p.sy_2,fx=p.fx;
    for (unsigned int y = 0; y < height; y++) {
      for (unsigned int x = 0; x < width; x++) {
        const double centered_y = (double)y - center_y;
        const double centered_x = (double)x - center_x;
        const double u = ctheta * centered_x - stheta * centered_y;
        const double v = ctheta * centered_y + stheta * centered_x;
        gabor_spatial[y * width + x] =
            scale * std::exp(-0.5 * (u * u / sx_2 + v * v / sy_2)) *
            std::cos(2.0 * M_PI * fx * u);
      }
    }
}
