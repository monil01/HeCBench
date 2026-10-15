/*
  Accumulate contributions of tissue source
  strengths "qt" and previous solute levels "ctprev" to tissue solute levels "ct".
  Each tissue point is assigned one or more threads: step is the number of threads
  This spreads it over more threads.
  TWS September 2014
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <chrono>
#include <cmath>
#include <cerrno>
#include <climits>
#include <cstring>
#include "kernel.h"
#include "state_io.h"

void reference(
    const   int *__restrict d_tisspoints,
    const float *__restrict d_gtt,
    const float *__restrict d_gbartt,
          float *__restrict d_ct,
    const float *__restrict d_ctprev,
    const float *__restrict d_qt,
    int nnt, int nntDev, int step, int isp);

static int positive(const char*s){
  if(!*s)return 0;
  for(const char*p=s;*p;++p)if(*p<'0'||*p>'9')return 0;
  errno=0;char*end;long value=strtol(s,&end,10);
  return errno||*end||value<=0||value>INT_MAX?0:static_cast<int>(value);
}
int main(int argc, char** argv) {
  if (argc != 3) {
    printf("Usage: %s <dimension of a 3D grid> <repeat>\n", argv[0]);
    return 1;
  }

  const int dim = positive(argv[1]);
  if (dim > 32) {
    printf("Maximum dimension is 32\n");
    return 1;
  }
  const int repeat = positive(argv[2]);

  if(!dim||!repeat){fprintf(stderr,"Positive dimension1..32 and repeat required\n");return 1;}
  const int nnt = dim * dim * dim;
  const int nntDev = 32*32*32;  // maximum number of tissue points
  const int nsp = 2;

    int* h_tisspoints = (int*) malloc (3*nntDev*sizeof(int));
  float* h_gtt = (float*) malloc (nsp*nntDev*sizeof(float));
  float* h_gbartt = (float*) malloc (nsp*nntDev*sizeof(float));
  float* h_ct = (float*) malloc (nntDev*sizeof(float));
  float* h_ctprev = (float*) malloc (nntDev*sizeof(float));
  float* h_qt = (float*) malloc (nntDev*sizeof(float));
  float* h_ct_gold = (float*) malloc (nntDev*sizeof(float));
  if(!h_tisspoints||!h_gtt||!h_gbartt||!h_ct||!h_ctprev||!h_qt||!h_ct_gold){
    free(h_tisspoints);free(h_gtt);free(h_gbartt);free(h_ct);free(h_ctprev);free(h_qt);free(h_ct_gold);
    fprintf(stderr,"Tissue allocation failed\n");return 1;
  }
  float warm[32*32*32];
  bool success=true;


  // bound the distance between any two 3D points
  for (int i = 0; i < 3 * nntDev; i++) {
    h_tisspoints[i] = rand() % (nntDev / 3);
  }
  for (int i = 0; i < nsp * nntDev; i++) {
    h_gtt[i] = rand() / (float)RAND_MAX;
    h_gbartt[i] = rand() / (float)RAND_MAX;
  }
  for (int i = 0; i < nntDev; i++) {
    h_ct[i] = h_ct_gold[i] = 0;
    h_ctprev[i] = rand() / (float)RAND_MAX;
    h_qt[i] = rand() / (float)RAND_MAX;
  }

  int step = 4; //a power of two

  {
    // quick verification and warmup
    for (int i = 0; i < 2; i++) {
      tissue(h_tisspoints,h_gtt,h_gbartt,h_ct,h_ctprev,h_qt,nnt,nntDev,step,2);
    }

    // may take long for a large grid on host
    for (int i = 0; i < 2; i++) {
      reference(h_tisspoints,h_gtt,h_gbartt,h_ct_gold,h_ctprev,h_qt,nnt,nntDev,step,2);
    }

    bool ok = true;
    for (int i = 0; i < nntDev; i++) {
      if (!std::isfinite(h_ct[i]) || !std::isfinite(h_ct_gold[i]) || fabsf(h_ct[i] - h_ct_gold[i]) > 1e-1) {
        printf("@%d: %f %f\n", i, h_ct[i], h_ct_gold[i]);
        ok = false;
        break;
      }
    }

    printf("%s\n", ok ? "PASS" : "FAIL");
    success=ok;
    memcpy(warm,h_ct,nntDev*sizeof(float));

    // timing kernel execution
    auto start = std::chrono::steady_clock::now();

    for (int i = 0; i < repeat; i++) {
      tissue(h_tisspoints,h_gtt,h_gbartt,h_ct,h_ctprev,h_qt,nnt,nntDev,step,2);
    }

    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    printf("Average kernel execution time: %f (s)\n", (time * 1e-9f) / repeat);
  }

  for(int i=0;i<nntDev;++i)
    if(!std::isfinite(h_ct[i])||!std::isfinite(h_ct_gold[i])||fabsf(h_ct[i]-h_ct_gold[i])>1e-1)success=false;
  const bool captured=tissue_state(h_tisspoints,h_gtt,h_gbartt,h_ct,h_ctprev,h_qt,h_ct_gold,warm,dim,repeat);
  free(h_tisspoints);
  free(h_gtt);
  free(h_gbartt);
  free(h_ct);
  free(h_ct_gold);
  free(h_ctprev);
  free(h_qt);

  return success&&captured?0:1;
}
