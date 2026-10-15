#include "pool.h"
#include <cmath>
// Original OMP host verification body, standalone local copy (no OMP header).
void pool_source(const float *h_image,float *h_output,int i_img_width,int i_img_height,int i_img_count) {
  const int Hstride=2,Vstride=2,pool_width=2,pool_height=2;
  const int o_img_width=i_img_width/2,o_img_height=i_img_height/2;
  for (int z = 0; z < i_img_count; z++) {
    for (int y = 0; y < o_img_height; y++) {
      for (int x = 0; x < o_img_width; x++) {
        const int xidx = Hstride*x;
        const int yidx = Vstride*y;
        float maxval = (float)0;
        for (int r = 0; r < pool_height; r++) {
          const int idxIntmp = ((z*i_img_height + yidx + r) * i_img_width) + xidx;
          for(int c = 0; c < pool_width; c++) {
            const int idxIn = idxIntmp + c;
            maxval = fmaxf(maxval, h_image[idxIn]);
          }
        }
        h_output[(((z * o_img_height) + y) * o_img_width) + x] = maxval;
      }
    }
  }
}
