#pragma once
void SourceEstep(int numTeams,int numThreads,int smemSize,
 const int *cols,const int *indptr,const bool *vali,const float *counts,
 bool init_gamma,int num_cols,int num_indptr,int num_topics,int num_iters,
 const float *alpha,const float *beta,float *gamma,float *grad_alpha,
 float *new_beta,float *train_losses,float *vali_losses,int *locks);
