#pragma once
// Copyright (c) 2021 Jisang Yoon. Apache2 license in LICENSE.
// Modified: ordinary serial API replaces original template/OMP runtime indices.
#define EPS 1e-6f
float ReduceSum(const float *vec,int length);
float Digamma(float x);
void EstepKernel(int numTeams,int numThreads,int smemSize,
 const int *cols,const int *indptr,const bool *vali,const float *counts,
 bool init_gamma,int num_cols,int num_indptr,int num_topics,int num_iters,
 const float *alpha,const float *beta,float *gamma,float *grad_alpha,
 float *new_beta,float *train_losses,float *vali_losses,int *locks);
