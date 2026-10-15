#pragma once
struct Parameters {
  double sx,sy,sx_2,sy_2,fx,ctheta,stheta,center_y,center_x,scale;
};
Parameters parameters(unsigned int height,unsigned int width,unsigned int par_T,double par_L,double theta);
void gabor_step(unsigned int height,unsigned int width,const Parameters& p,double* gabor_spatial);
