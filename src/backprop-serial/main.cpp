#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <chrono>
#include "backprop.h"
#include "kernels.h"
#include "training.h"
#include "reference.h"
#include "state_io.h"

unsigned int num_threads=0,num_blocks=0;
#ifndef BP_NO_MAIN
int main(int argc,char **argv) {return setup(argc,argv);}
#endif

int bpnn_train_kernel(BPNN *net,float *eo,float *eh) {
  const int in=net->input_n,hid=net->hidden_n,out=net->output_n;
  if(in<=0 || in%BLOCK_SIZE || hid!=16 || out!=1) {
    fprintf(stderr,"Source kernel requires positive multiple16 input and16/1 hidden/output\n");
    return 1;
  }
  const unsigned num_blocks=in/BLOCK_SIZE;
  size_t count=(size_t)(in+1)*(hid+1),bytes=count*sizeof(float);
  float *input_weights_one_dim=(float*)malloc(bytes);
  float *input_weights_one_dim_r=(float*)malloc(bytes);
  float *input_weights_prev_one_dim=(float*)malloc(bytes);
  float *partial_sum=(float*)calloc((size_t)num_blocks*WIDTH,sizeof(float));
  if(!input_weights_one_dim || !input_weights_one_dim_r || !input_weights_prev_one_dim || !partial_sum) {
    fprintf(stderr,"Training allocation failed\n");exit(1);
  }
  int m=0;
  for(int k=0;k<=in;++k) for(int j=0;j<=hid;++j) {
    input_weights_one_dim[m]=net->input_weights[k][j];
    input_weights_one_dim_r[m]=net->input_weights[k][j];
    input_weights_prev_one_dim[m]=net->input_prev_weights[k][j]; ++m;
  }
  FILE *snapshot=state_open(net);
  bool saved=state_record(snapshot,0,net,input_weights_one_dim,input_weights_prev_one_dim,partial_sum,0,0);
  printf("Performing device offload\n");
  auto start=std::chrono::steady_clock::now();
  float out_err,hid_err;
  float *device_old=production_train(net,input_weights_one_dim,input_weights_prev_one_dim,partial_sum,&out_err,&hid_err);
  auto end=std::chrono::steady_clock::now();
  auto time=std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
  printf("Device offloading time = %lf(s)\n",time*1e-9);
  if(eo) *eo=out_err;
  if(eh) *eh=hid_err;
  // Keep only observable momentum storage alive until its post-timing snapshot.
  saved=state_record(snapshot,1,net,input_weights_one_dim,device_old,partial_sum,out_err,hid_err) && saved;
  free(device_old);
  float ref_eo,ref_eh;
  reference(in,hid,out,net,input_weights_one_dim_r,input_weights_prev_one_dim,partial_sum,&ref_eo,&ref_eh);
  saved=state_record(snapshot,2,net,input_weights_one_dim_r,input_weights_prev_one_dim,partial_sum,ref_eo,ref_eh) && saved;
  saved=state_close(snapshot) && saved;
  bool ok=saved;
  for(size_t i=0;i<count;++i)
    if(!isfinite(input_weights_one_dim[i]) || !isfinite(input_weights_one_dim_r[i]) ||
       fabsf(input_weights_one_dim[i]-input_weights_one_dim_r[i])>=1e-3f) ok=false;
  printf("%s\n",ok?"PASS":"FAIL");
#ifdef OUTPUT
  for(int i=0;i<in+1;++i) printf("i=%d input_units=%f\n",i,net->input_units[i]);
  for(size_t i=0;i<count;++i) printf("i=%zu input_weights=%f\n",i,input_weights_one_dim[i]);
#endif
  free(input_weights_prev_one_dim); free(partial_sum);
  free(input_weights_one_dim); free(input_weights_one_dim_r);
  return ok?0:1;
}
