#include "training.h"
#include "kernels.h"
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <math.h>

float *production_train(BPNN *net,float *input_weights_one_dim,
                        const float *input_weights_prev_one_dim,float *partial_sum,
                        float *eo,float *eh) {
  const int in=net->input_n,hid=net->hidden_n,out=net->output_n;
  const unsigned num_blocks=in/BLOCK_SIZE;
  size_t bytes=(size_t)(in+1)*(hid+1)*sizeof(float);
  // Explicit CUDA host/device-value separation, not OMP's stale map(to) delta.
  float *device_input=(float*)malloc((in+1)*sizeof(float));
  float *device_weights=(float*)malloc(bytes);
  float *device_old=(float*)malloc(bytes);
  float *device_delta=(float*)malloc((hid+1)*sizeof(float));
  if(!device_input || !device_weights || !device_old || !device_delta) {
    fprintf(stderr,"Training buffer allocation failed\n");exit(1);
  }
  memcpy(device_input,net->input_units,(in+1)*sizeof(float));
  memcpy(device_weights,input_weights_one_dim,bytes);
  forward_teams(device_input,device_weights,partial_sum,in,hid);
  for(int j=1;j<=hid;++j) {
    float sum=0.f;
    for(unsigned k=0;k<num_blocks;++k) sum+=partial_sum[k*hid+j-1];
#ifdef DEBUG
    printf("j=%d sum=%f\n",j,sum);
#endif
    sum+=net->input_weights[0][j];
    net->hidden_units[j]=float(1.0/(1.0+exp(-sum)));
  }
  float out_err,hid_err;
  bpnn_layerforward(net->hidden_units,net->output_units,net->hidden_weights,hid,out);
  bpnn_output_error(net->output_delta,net->target,net->output_units,out,&out_err);
  bpnn_hidden_error(net->hidden_delta,hid,net->output_delta,out,net->hidden_weights,net->hidden_units,&hid_err);
  bpnn_adjust_weights(net->output_delta,out,net->hidden_units,hid,net->hidden_weights,net->hidden_prev_weights);
  // Source forward overwrote every lane's weight. Restore ORIGINAL weights.
  memcpy(device_weights,input_weights_one_dim,bytes);
  memcpy(device_old,input_weights_prev_one_dim,bytes);
  memcpy(device_delta,net->hidden_delta,(hid+1)*sizeof(float));
  adjust_teams(device_input,device_weights,device_delta,device_old,in,hid);
  memcpy(input_weights_one_dim,device_weights,bytes);
  free(device_input); free(device_weights); free(device_delta);
  *eo=out_err;*eh=hid_err;
  return device_old;
}
