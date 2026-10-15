#ifndef _CCS_H_
#define _CCS_H_

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <ctype.h>
#include <sys/types.h>
#include <math.h>
#include <time.h>
#include <cstdint>
#include <stdexcept>
#include <cmath>
#include <vector>

#define SUCCESS                  0
#define TRUE                     1
#define FALSE                    0
#define FAIL                    -1

#define mingene   10    //minimum number of genes in a bicluster
#define minsample 10    //minimum number of samples in a bicluster
#define MAXB      1000  //default number of base gene (outer loop) in the decreasing order of SD to consider for forming the biclusters. Overide if -m number>1000 is used


#define BUFFER_MAXSIZE 1048576


struct gn{
  char *id;
  int indx;
  float *x;
};

struct bicl{
  char *sample,*data;
  int samplecount,datacount;
  float score;
};

struct pair_r{
 float r,n_r;
};

#define MAXSAMPLE 200
struct Coverage {
  uint64_t calls, teams, seed_pairs, mask_branches, correlations, seed_accepts,
           augment_trials, augment_accepts, candidates, selections;
};
extern Coverage ccs_coverage;
struct PairTrace {
  int lhs,rhs,width,seed_lhs,seed_rhs,family;
  float selected,complement;
  uint64_t mask[4];
};
extern bool ccs_capture;
extern std::vector<PairTrace> ccs_pair_trace;
void getmatrixsize(FILE*,int*,int*);
void readgene(char*,struct gn*,char**,int,int);
struct pair_r comput_r(char*,int,int,int,int,struct gn*);
double between_bicluster_correlation(struct gn*,struct bicl*,int,int,int,int,double);
void mergebcl(struct bicl*,int,int,int,int,double);
void printbicluster(FILE*,struct gn*,char**,int,int,int,double,struct bicl*,int,float);
struct pair_r compute(float*,float*,const char*,int,int,int,int,const float*);
void compute_bicluster(const float*,int,int,int,float,char*,char*,float*,int*,int*,char*,char*);
void printUsage();

#endif  // _CCS_H_
