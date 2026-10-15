#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <errno.h>
#include <limits.h>
#include "backprop.h"
//#include "omp.h"


int layer_size = 0;

int backprop_face()
{
  BPNN *net;
  float out_err, hid_err;
  net = bpnn_create(layer_size, 16, 1); // (16, 1 can not be changed)
  
  printf("Input layer size : %d\n", layer_size);
  load(net);
  //entering the training kernel, only one iteration
  printf("Starting training kernel\n");
  int status=bpnn_train_kernel(net, &out_err, &hid_err);
  bpnn_free(net);
  printf("\nFinish the training for one iteration\n");
  return status;
}

int setup(int argc, char **argv)
{
  int seed;

  if (argc!=2){
    fprintf(stderr, "Usage: %s <number of input nodes>\n", argv[0]);
    exit(-1);
  }
  errno=0;
  char *end;
  long parsed=strtol(argv[1],&end,10);
  if(errno || !*argv[1] || *end || parsed<=0 || parsed>(INT_MAX/17)-1 ||
     ((unsigned long long)parsed+1)*17*sizeof(float)>UINT_MAX) {
    fprintf(stderr,"Invalid/overflowing positive input size\n");
    return 1;
  }
  layer_size=(int)parsed;
  if (layer_size%16!=0){
    fprintf(stderr, "The number of input nodes must be divided by 16\n");
    exit(-1);
  }

  seed = 7;   
  bpnn_initialize(seed);
  return backprop_face();
}
