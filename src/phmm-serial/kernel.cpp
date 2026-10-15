// Source MIT license is retained in LICENSE; derived from original OMP/CUDA.
#include "kernel.h"
#include <cstdio>
#include <cstdlib>
void pair_HMM_forward(int teams,int threads,int cur_i,int cur_j,
    const fArray *__restrict forward_matrix_in,const tArray *__restrict transitions,
    const fArray *__restrict emissions,const lArray *__restrict likelihood,
    const sArray *__restrict start_transitions,fArray *__restrict forward_matrix_out) {
  if(teams!=batch || threads!=states-1 || cur_i<1 || cur_i>x_dim ||
      cur_j<0 || cur_j>y_dim || !forward_matrix_in || !transitions ||
      !emissions || !likelihood || !start_transitions || !forward_matrix_out ||
      forward_matrix_in==forward_matrix_out) {
    std::fprintf(stderr,"Invalid PHMM launch\n");std::exit(1);
  }
  for(int batch_id=0;batch_id<teams;++batch_id) {
    // Original first-columnbase reads e[0] even in other batch teams.
    // Unwritten rows are zero-defined; native j>=1 never uses that branch.
    double e[batch][states-1]={};
    double f01[1][batch][2],mul_3d[1][batch][2],mul_4d[4][batch][1][2];
    double private_t[states-1][2][2][batch][2][2];
    for(int states_id=0;states_id<threads;++states_id) {
      e[batch_id][states_id]=emissions[cur_i][cur_j][batch_id][states_id];
      auto &t=private_t[states_id];
      for(int k=0;k<2;++k)for(int l=0;l<2;++l) {
        t[0][0][batch_id][k][l]=transitions[cur_i-1][batch_id][k][l];
        t[0][1][batch_id][k][l]=transitions[cur_i-1][batch_id][k][l];
        t[1][0][batch_id][k][l]=transitions[cur_i][batch_id][k][l];
        t[1][1][batch_id][k][l]=transitions[cur_i][batch_id][k][l];
      }
    } // source initialization publication barrier
    if(cur_j==0) {
      if(cur_i==1) {
        for(int states_id=0;states_id<threads;++states_id)
          forward_matrix_out[1][0][batch_id][states_id]=start_transitions[batch_id][states_id]*e[0][states_id];
      } else {
        double private_t01[states-1][batch][2][2];
        for(int states_id=0;states_id<threads;++states_id) {
          auto &t=private_t[states_id];
          for(int j=0;j<2;++j)for(int k=0;k<2;++k)
            private_t01[states_id][batch_id][j][k]=t[0][1][batch_id][j][k];
          f01[0][batch_id][states_id]=forward_matrix_in[cur_i-1][0][batch_id][states_id];
        }
        for(int states_id=0;states_id<threads;++states_id) {
          double s=0;
          for(int k=0;k<2;++k)s+=f01[0][batch_id][k]*private_t01[states_id][batch_id][k][states_id];
          s*=e[batch_id][states_id]*likelihood[0][1][batch_id][states_id];
          mul_3d[0][batch_id][states_id]=s;
        }
        for(int states_id=0;states_id<threads;++states_id)
          forward_matrix_out[cur_i][0][batch_id][states_id]=mul_3d[0][batch_id][states_id];
      }
    } else {
      double private_f[states-1][2][2][batch][1][2];
      for(int states_id=0;states_id<threads;++states_id) {
        auto &f=private_f[states_id];
        for(int i=0;i<2;++i) {
          f[0][0][batch_id][0][i]=forward_matrix_in[cur_i-1][cur_j-1][batch_id][i];
          f[0][1][batch_id][0][i]=forward_matrix_in[cur_i-1][cur_j][batch_id][i];
          f[1][0][batch_id][0][i]=forward_matrix_in[cur_i][cur_j-1][batch_id][i];
          f[1][1][batch_id][0][i]=forward_matrix_in[cur_i][cur_j][batch_id][i];
        }
      }
      for(int states_id=0;states_id<threads;++states_id) {
        auto &f=private_f[states_id];auto &t=private_t[states_id];
        double s0=0,s1=0,s2=0,s3=0;
        for(int k=0;k<2;++k) {
          s0+=f[0][0][batch_id][0][k]*t[0][0][batch_id][k][states_id];
          s1+=f[0][1][batch_id][0][k]*t[0][1][batch_id][k][states_id];
          s2+=f[1][0][batch_id][0][k]*t[1][0][batch_id][k][states_id];
          s3+=f[1][1][batch_id][0][k]*t[1][1][batch_id][k][states_id];
        }
        s0*=likelihood[0][0][batch_id][states_id];
        s1*=likelihood[0][1][batch_id][states_id];
        s2*=likelihood[1][0][batch_id][states_id];
        s3*=likelihood[1][1][batch_id][states_id];
        mul_4d[0][batch_id][0][states_id]=s0;
        mul_4d[1][batch_id][0][states_id]=s1;
        mul_4d[2][batch_id][0][states_id]=s2;
        mul_4d[3][batch_id][0][states_id]=s3;
      } // source all-state partials published
      // Preserve both source lanes' duplicate identical target-state stores.
      for(int states_id=0;states_id<threads;++states_id)for(int j=0;j<2;++j) {
        double summation=mul_4d[0][batch_id][0][j]+mul_4d[1][batch_id][0][j]+
                         mul_4d[2][batch_id][0][j]+mul_4d[3][batch_id][0][j];
        summation*=e[batch_id][j];
        forward_matrix_out[cur_i][cur_j][batch_id][j]=summation;
      }
    }
  }
}
