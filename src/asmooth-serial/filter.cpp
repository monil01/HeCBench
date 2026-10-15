#include "filter.h"

// Literal OMP kernel bodies, serialized in source x/y and i/j order.
void choose_boxes(int Lx,int Ly,int Threshold,int MaxRad,const float* img,int* box,float* norm) {
  for (int x = 0; x < Lx; x++) {
    for (int y = 0; y < Ly; y++) {
      float sum = 0.f;
      int s = 1;
      int q = 1;
      int ksum = 0;
      while (sum < Threshold && q < MaxRad) {
        s = q;
        sum = 0.f;
        ksum = 0;
        for (int i = -s; i < s+1; i++)
          for (int j = -s; j < s+1; j++)
            if (x-s >=0 && x+s < Lx && y-s >=0 && y+s < Ly) {
              sum += img[(x+i)*Ly+y+j];
              ksum++;
            }
        q++;
      }
      box[x*Ly+y] = s;
      for (int i = -s; i < s+1; i++)
        for (int j = -s; j < s+1; j++)
          if (x-s >=0 && x+s < Lx && y-s >=0 && y+s < Ly)
            if (ksum != 0) norm[(x+i)*Ly+y+j] += 1.f / (float)ksum;
    }
  }
}
void normalize_image(int Lx,int Ly,float* img,const float* norm) {
  for (int x = 0; x < Lx; x++)
    for (int y = 0; y < Ly; y++)
      if (norm[x*Ly+y] != 0) img[x*Ly+y] /= norm[x*Ly+y];
}
void resmooth_image(int Lx,int Ly,const float* img,const int* box,float* out) {
  for (int x = 0; x < Lx; x++) {
    for (int y = 0; y < Ly; y++) {
      int s = box[x*Ly+y];
      float sum = 0.f;
      int ksum = 0;
      for (int i = -s; i < s+1; i++)
        for (int j = -s; j < s+1; j++) {
          if (x-s >=0 && x+s < Lx && y-s >=0 && y+s < Ly) {
            sum += img[(x+i)*Ly+y+j];
            ksum++;
          }
        }
      if (ksum != 0) out[x*Ly+y] = sum / (float)ksum;
    }
  }
}
