#ifndef BACKPROP_SOURCE_CPU_H
#define BACKPROP_SOURCE_CPU_H
#include "backprop.h"
#include <math.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#define BP_SOURCE_ABS(x) (((x)>0.0)?(x):(-(x)))
namespace SourceCPU {
float source_squash(float x)
{
  //float m;
  //x = -x;
  //m = 1 + x + x*x/2 + x*x*x/6 + x*x*x*x/24 + x*x*x*x*x/120;
  //return(1.0 / (1.0 + m));
  return (1.0 / (1.0 + exp(-x)));
}


void source_bpnn_layerforward(float *l1, float *l2, float **conn, int n1, int n2)
{
  float sum;
  int j, k;

  /*** Set up thresholding unit ***/
  l1[0] = 1.0;
/*** For each unit in second layer ***/
  for (j = 1; j <= n2; j++) {

    /*** Compute weighted sum of its inputs ***/
    sum = 0.0;
    for (k = 0; k <= n1; k++) {	
      sum += conn[k][j] * l1[k]; 
    }
    l2[j] = source_squash(sum);
  }
}

void source_bpnn_output_error(float *delta, float *target, float *output, int nj, float *err)  
{
  int j;
  float o, t, errsum;
  errsum = 0.0;
  for (j = 1; j <= nj; j++) {
    o = output[j];
    t = target[j];
    delta[j] = o * (1.0 - o) * (t - o);
    errsum += BP_SOURCE_ABS(delta[j]);
  }
  *err = errsum;
}


void source_bpnn_hidden_error(float *delta_h,   
					   int nh, 
					   float *delta_o, 
					   int no, 
					   float **who, 
					   float *hidden, 
					   float *err)
{
  int j, k;
  float h, sum, errsum;

  errsum = 0.0;
  for (j = 1; j <= nh; j++) {
    h = hidden[j];
    sum = 0.0;
    for (k = 1; k <= no; k++) {
      sum += delta_o[k] * who[j][k];
    }
    delta_h[j] = h * (1.0 - h) * sum;
    errsum += BP_SOURCE_ABS(delta_h[j]);
  }
  *err = errsum;
}


void source_bpnn_adjust_weights(float *delta, int ndelta, float *ly, int nly, float **w, float **oldw)
{
  float new_dw;
  int k, j;
  ly[0] = 1.0;

for (j = 1; j <= ndelta; j++) {
    for (k = 0; k <= nly; k++) {
      new_dw = ((ETA * delta[j] * ly[k]) + (MOMENTUM * oldw[k][j]));
	  w[k][j] += new_dw;
	  oldw[k][j] = new_dw;
    }
  }
}


void source_kernel_layerforward_ref(
  const float*__restrict__ input,
        float*__restrict__ input_weights,
        float*__restrict__ hidden_partial_sum,
  const int num_blocks,
  const int hid) 
{
  for (int by = 0; by < num_blocks; by++) {
    float input_node[HEIGHT];
    float weight_matrix[HEIGHT * WIDTH];
    for (int ty = 0; ty < BLOCK_SIZE; ty++)
      for (int tx = 0; tx < BLOCK_SIZE; tx++) {
        int index = ( hid + 1 ) * HEIGHT * by + ( hid + 1 ) * ty + tx + 1 + ( hid + 1 ) ;  
        int index_in = HEIGHT * by + ty + 1;
        if ( tx == 0 )
          input_node[ty] = input[index_in] ;
        weight_matrix[ty * WIDTH + tx] = input_weights[index];
      }

    for (int ty = 0; ty < BLOCK_SIZE; ty++)
      for (int tx = 0; tx < BLOCK_SIZE; tx++)
        weight_matrix[ty * WIDTH + tx] = weight_matrix[ty * WIDTH + tx] * input_node[ty];

    for ( int i = 1 ; i <= HEIGHT ; i=i*2){
       int power_two = i; 
       for (int ty = 0; ty < BLOCK_SIZE; ty++)
         for (int tx = 0; tx < BLOCK_SIZE; tx++)
           if( ty % power_two == 0 )
              weight_matrix[ty * WIDTH + tx]= weight_matrix[ty * WIDTH + tx] +
                                              weight_matrix[(ty + power_two/2)* WIDTH + tx];
    }

    for (int ty = 0; ty < BLOCK_SIZE; ty++)
      for (int tx = 0; tx < BLOCK_SIZE; tx++) {
        int index = ( hid + 1 ) * HEIGHT * by + ( hid + 1 ) * ty + tx + 1 + ( hid + 1 ) ;  
        input_weights[index] =  weight_matrix[ty * WIDTH + tx];
      }

    for (int ty = 0; ty < BLOCK_SIZE; ty++)
      hidden_partial_sum[by * hid + ty] = weight_matrix[ty];
  }
}

void source_kernel_adjust_weights_ref (
  const float*__restrict__ ly, 
       float *__restrict__ w, 
  const float*__restrict__ delta, 
        float*__restrict__ oldw, 
  const int num_blocks,
  const int hid) 
{
  for (int by = 0; by < num_blocks; by++) {
    for (int ty = 0; ty < BLOCK_SIZE; ty++)
      for (int tx = 0; tx < BLOCK_SIZE; tx++) {
        int index =  ( hid + 1 ) * HEIGHT * by + ( hid + 1 ) * ty + tx + 1 + ( hid + 1 ) ;  
        int index_y = HEIGHT * by + ty + 1;
        int index_x = tx + 1;
        w[index] += ((ETA * delta[index_x] * ly[index_y]) + (MOMENTUM * oldw[index]));
        oldw[index] = ((ETA * delta[index_x] * ly[index_y]) + (MOMENTUM * oldw[index]));
      }
      
    for (int tx = 0; tx < BLOCK_SIZE; tx++) {
      int index_x = tx + 1;
      w[index_x] += ((ETA * delta[index_x]) + (MOMENTUM * oldw[index_x]));
      oldw[index_x] = ((ETA * delta[index_x]) + (MOMENTUM * oldw[index_x]));
    }
  }
}


// Literal original CUDA adjustment body, with explicit by/ty/tx phases.
// Deliberately distinct from original native reference's per-block bias bug.
static void source_adjust_cuda(const float *ly,float *w,const float *delta,
                               float *oldw,int blocks,int hid) {
  for(int by=0;by<blocks;++by) {
    for(int ty=0;ty<BLOCK_SIZE;++ty) for(int tx=0;tx<BLOCK_SIZE;++tx) {
      int index=(hid+1)*HEIGHT*by+(hid+1)*ty+tx+1+(hid+1);
      int index_y=HEIGHT*by+ty+1,index_x=tx+1;
      w[index]+=((ETA*delta[index_x]*ly[index_y])+(MOMENTUM*oldw[index]));
      oldw[index]=((ETA*delta[index_x]*ly[index_y])+(MOMENTUM*oldw[index]));
    }
    for(int ty=0;ty<BLOCK_SIZE;++ty) for(int tx=0;tx<BLOCK_SIZE;++tx) {
      int index_x=tx+1;
      if(ty==0 && by==0) {
        w[index_x]+=((ETA*delta[index_x])+(MOMENTUM*oldw[index_x]));
        oldw[index_x]=((ETA*delta[index_x])+(MOMENTUM*oldw[index_x]));
      }
    }
  }
}
}
#undef BP_SOURCE_ABS
#endif
