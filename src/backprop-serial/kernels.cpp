#include "kernels.h"

void forward_teams(const float *input,float *weights,float *partials,int in,int hid) {
  for(int by=0;by<in/BLOCK_SIZE;++by) {
    float input_node[HEIGHT],weight_matrix[HEIGHT*WIDTH];
    for(int lane=0;lane<THREADS;++lane) {
      int tx=lane%BLOCK_SIZE,ty=lane/BLOCK_SIZE;
      int index_in=HEIGHT*by+ty+1;
      if(tx==0) input_node[ty]=input[index_in];
    } // source input publication barrier
    for(int lane=0;lane<THREADS;++lane) {
      int tx=lane%BLOCK_SIZE,ty=lane/BLOCK_SIZE;
      int index=(hid+1)*HEIGHT*by+(hid+1)*ty+tx+1+(hid+1);
      weight_matrix[ty*WIDTH+tx]=weights[index];
    } // source weight publication barrier
    for(int lane=0;lane<THREADS;++lane) {
      int tx=lane%BLOCK_SIZE,ty=lane/BLOCK_SIZE;
      weight_matrix[ty*WIDTH+tx]=weight_matrix[ty*WIDTH+tx]*input_node[ty];
    } // source product publication barrier
    // Deliberately preserve source i=1 self-add, then2,4,8,16. NOT a corrected
    // ordinary dot product: the first stage doubles all sixteen products.
    for(int i=1;i<=HEIGHT;i=i*2) {
      int power_two=i;
      for(int lane=0;lane<THREADS;++lane) {
        int tx=lane%BLOCK_SIZE,ty=lane/BLOCK_SIZE;
        if(ty%power_two==0)
          weight_matrix[ty*WIDTH+tx]=weight_matrix[ty*WIDTH+tx]+
              weight_matrix[(ty+power_two/2)*WIDTH+tx];
      }
    } // one full-lane barrier per tree level
    for(int lane=0;lane<THREADS;++lane) {
      int tx=lane%BLOCK_SIZE,ty=lane/BLOCK_SIZE;
      int index=(hid+1)*HEIGHT*by+(hid+1)*ty+tx+1+(hid+1);
      weights[index]=weight_matrix[ty*WIDTH+tx];
    } // source mutated weight publication barrier (writes are not omitted)
    for(int lane=0;lane<THREADS;++lane) {
      int tx=lane%BLOCK_SIZE,ty=lane/BLOCK_SIZE;
      if(tx==0) partials[by*hid+ty]=weight_matrix[tx*WIDTH+ty];
    }
  }
}

void adjust_teams(const float *input,float *weights,const float *delta,float *old,int in,int hid) {
  for(int by=0;by<in/BLOCK_SIZE;++by) {
    for(int lane=0;lane<THREADS;++lane) {
      int tx=lane%BLOCK_SIZE,ty=lane/BLOCK_SIZE;
      int index=(hid+1)*HEIGHT*by+(hid+1)*ty+tx+1+(hid+1);
      int index_y=HEIGHT*by+ty+1,index_x=tx+1;
      weights[index]+=((ETA*delta[index_x]*input[index_y])+(MOMENTUM*old[index]));
      old[index]=((ETA*delta[index_x]*input[index_y])+(MOMENTUM*old[index]));
    } // source update barrier before unique block0 bias update
    for(int lane=0;lane<THREADS;++lane) {
      int tx=lane%BLOCK_SIZE,ty=lane/BLOCK_SIZE;
      int index_x=tx+1;
      if(ty==0 && by==0) {
        weights[index_x]+=((ETA*delta[index_x])+(MOMENTUM*old[index_x]));
        old[index_x]=((ETA*delta[index_x])+(MOMENTUM*old[index_x]));
      }
    }
  }
}
