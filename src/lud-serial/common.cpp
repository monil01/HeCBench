#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include <time.h>
#include <math.h>

#include "common.h"
#include "lud.h"
#include <stdint.h>
#include <limits>
#include <errno.h>
#include <limits.h>

func_ret_t 
create_matrix_from_file(float **mp, const char* filename, int *size_p){
  int i, j, size;
  float *m;
  FILE *fp = NULL;

  fp = fopen(filename, "rb");
  if ( fp == NULL) {
      return RET_FAILURE;
  }

  char dimension[64],*end=NULL;
  if(fscanf(fp,"%63s",dimension)!=1) { fclose(fp); return RET_FAILURE; }
  errno=0;
  long parsed=strtol(dimension,&end,10);
  if(errno || end==dimension || *end || parsed<16 || parsed>INT_MAX || parsed%16) {
    fclose(fp); return RET_FAILURE;
  }
  size=(int)parsed;
  if((size_t)size>SIZE_MAX/sizeof(float)/(size_t)size) { fclose(fp); return RET_FAILURE; }
  
  size_t s = (size_t)size;
  m = (float*) malloc(s * s * sizeof(float));
  if ( m == NULL) {
      fclose(fp);
      return RET_FAILURE;
  }

  for (i=0; i < size; i++) {
      for (j=0; j < size; j++) {
          if(fscanf(fp, "%f", m+i*s+j)!=1 || !isfinite(m[i*s+j])) {
              free(m); fclose(fp); return RET_FAILURE;
          }
      }
  }

  fclose(fp);

  *size_p = size;
  *mp = m;

  return RET_SUCCESS;
}


void
matrix_multiply(float *inputa, float *inputb, float *output, int size){
  int i, j, k;
  size_t s = (size_t)size;
  for (i=0; i < size; i++)
    for (k=0; k < size; k++)
      for (j=0; j < size; j++)
        output[i*s+j] = inputa[i*s+k] * inputb[k*s+j];

}

void
lud_verify(float *m,float *lu,int n) { lud_reconstruct(m,lu,n,true); }

void
matrix_duplicate(float *src, float **dst, int matrix_dim) {
   size_t s = (size_t)matrix_dim * matrix_dim * sizeof(float); 
   float *p = (float *) malloc (s);
   if(!p) { *dst=NULL; return; }
   memcpy(p, src, s);
   *dst = p;
}

void
print_matrix(float *m, int matrix_dim) {
    int i, j;
    size_t s = (size_t)matrix_dim;
    for (i=0; i<matrix_dim;i++) {
      for (j=0; j<matrix_dim;j++)
        printf("%f ", m[i*s+j]);
      printf("\n");
    }
}


// Generate well-conditioned matrix internally  by Ke Wang 2013/08/07 22:20:06

func_ret_t
create_matrix(float **mp, int size){
  float *m;
  int i,j;
  float lamda = -0.001;
  if(size<16 || size%16 || (size_t)size>SIZE_MAX/sizeof(float)/(size_t)size) return RET_FAILURE;
  // Allocate matrix first, fail before coefficient allocation on unsafe sizes.
  m=(float*)malloc((size_t)size*size*sizeof(float));
  if(!m) return RET_FAILURE;
  float *coe=(float*)malloc(((size_t)size*2-1)*sizeof(float));
  if(!coe) { free(m); return RET_FAILURE; }
  float coe_i =0.0;

  for (i=0; i < size; i++)
    {
      coe_i = 10*exp(lamda*i); 
      j=size-1+i;     
      coe[j]=coe_i;
      j=size-1-i;     
      coe[j]=coe_i;
    }

  size_t s = (size_t)size;
  for (i=0; i < size; i++) {
      for (j=0; j < size; j++) {
	m[i*s+j]=coe[size-1-i+j];
      }
  }

  free(coe);
  *mp = m;

  return RET_SUCCESS;
}
