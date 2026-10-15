#pragma once
#include <stddef.h>
#define WARMUPS         1000
#define NSPEEDS         9
#define LOCALSIZEX      128
#define LOCALSIZEY      1

/* dump output files for verification */
#define FINALSTATEFILE  "final_state.dat"
#define AVVELSFILE      "av_vels.dat"

/* struct to hold the parameter values */
typedef struct
{
  int   nx;            /* no. of cells in x-direction */
  int   ny;            /* no. of cells in y-direction */
  int   maxIters;      /* no. of iterations */
  int   reynolds_dim;  /* dimension for Reynolds number */
  float density;       /* density per link */
  float accel;         /* density redistribution */
  float omega;         /* relaxation parameter */
} t_param;

/* struct to hold the 'speed' values */
typedef struct
{
  float speeds[NSPEEDS];
} t_speed;


void lbm_step(const t_param& p,float* const in[9],float* const out[9],const int* obstacles,
              float* partial,int* counts,int step,float* fields=nullptr);
void source_step(const t_param& p,float* const in[9],float* const out[9],const int* obstacles,
                 float* partial,int* counts,int step,float* fields=nullptr);
float source_reynolds(t_param params,t_speed* cells,int* obstacles);
int source_write(t_param params,t_speed* cells,int* obstacles,float* averages);
