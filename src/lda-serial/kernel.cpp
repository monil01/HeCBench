// Copyright (c) 2021 Jisang Yoon. Apache2 license in LICENSE.
// Serial repair: explicit whole-lane phases, canonical read/write barriers,
// source FP32 operations and every per-lane source reduction evaluation.
#include "kernel.h"
#include <vector>
#include <cmath>
#include <stdexcept>

void EstepKernel(int numTeams,int numThreads,int smemSize,
 const int *__restrict cols,const int *__restrict indptr,const bool *__restrict vali,
 const float *__restrict counts,bool init_gamma,int num_cols,int num_indptr,
 int num_topics,int num_iters,const float *__restrict alpha,const float *__restrict beta,
 float *__restrict gamma,float *__restrict grad_alpha,float *__restrict new_beta,
 float *__restrict train_losses,float *__restrict vali_losses,int *__restrict locks)
{
  if(numTeams<=0||numThreads<=0||num_topics<=0||num_iters<=0||num_cols<0||
     num_indptr<0||num_topics>smemSize/4)
    throw std::invalid_argument("Invalid LDA geometry/shared capacity");
  for(int blockIdx_x=0;blockIdx_x<numTeams;++blockIdx_x){
    std::vector<float> shared_memory(smemSize);
    std::vector<float> phi_sums(numThreads),word_losses(numThreads),gamma_sums(numThreads),train_sums(numThreads),vali_sums(numThreads);
    float *_new_gamma=shared_memory.data(),*_phi=_new_gamma+num_topics;
    float *_loss_vec=_phi+num_topics,*_vali_phi_sum=_loss_vec+num_topics;
    float *_grad_alpha=grad_alpha+num_topics*blockIdx_x;
    for(int i=blockIdx_x;i<num_indptr;i+=numTeams){
      const int beg=indptr[i],end=indptr[i+1];
      if(beg<0||end<beg||end>num_cols)throw std::invalid_argument("Invalid LDA CSR row");
      float *_gamma=gamma+num_topics*i;
      if(init_gamma)
        for(int lane=0;lane<numThreads;++lane)
          for(int j=lane;j<num_topics;j+=numThreads)
            _gamma[j]=alpha[j]+(end-beg)/num_topics; // SOURCE INTEGER division.
      // Source barrier after all gamma initialization.
      for(int lane=0;lane<numThreads;++lane)
        for(int j=lane;j<num_topics;j+=numThreads)_vali_phi_sum[j]=0.f;
      for(int j=0;j<num_iters;++j){
        for(int lane=0;lane<numThreads;++lane)
          for(int k=lane;k<num_topics;k+=numThreads)_new_gamma[k]=0.f;
        // All-lane clear complete before any word consumes the shared vector.
        for(int k=beg;k<end;++k){
          const int w=cols[k];const bool _vali=vali[k];const float c=counts[k];
          if(w<0||w>=num_cols)throw std::invalid_argument("Invalid LDA word index");
          if(!_vali||j+1==num_iters){
            for(int lane=0;lane<numThreads;++lane)
              for(int l=lane;l<num_topics;l+=numThreads)
                _phi[l]=beta[w*num_topics+l]*expf(Digamma(_gamma[l]));
            // ALL reads/reductions before ANY normalization writes. Original
            // OMP lacks this readiness boundary; its read/write race is NOT a
            // deterministic reference. Retain each lane's full FP32 left fold.
            for(int lane=0;lane<numThreads;++lane){
              phi_sums[lane]=ReduceSum(_phi,num_topics);
              if(!(phi_sums[lane]>0)||!std::isfinite(phi_sums[lane]))
                throw std::runtime_error("Nonfinite/zero LDA phi normalization");
            }
            for(int lane=0;lane<numThreads;++lane)
              for(int l=lane;l<num_topics;l+=numThreads){
                _phi[l]/=phi_sums[lane];
                if(_vali)_vali_phi_sum[l]+=_phi[l]*c;
                else _new_gamma[l]+=_phi[l]*c;
              }
          }
          if(j+1==num_iters){
            if(!_vali){
              // Logical lane0 acquire, all-lane update, lane0 release. No
              // concurrency/atomic runtime; nonzero entry lock would deadlock
              // the source, so fail explicitly instead of spinning forever.
              if(locks[w])throw std::runtime_error("Held LDA word lock");
              locks[w]=1;
              for(int lane=0;lane<numThreads;++lane)
                for(int l=lane;l<num_topics;l+=numThreads)new_beta[w*num_topics+l]+=_phi[l]*c;
              locks[w]=0;
            }
            for(int lane=0;lane<numThreads;++lane)
              for(int l=lane;l<num_topics;l+=numThreads){
                _loss_vec[l]=logf(fmaxf(beta[w*num_topics+l],EPS));
                _loss_vec[l]-=logf(fmaxf(_phi[l],EPS));
                _loss_vec[l]*=_phi[l];
              }
            for(int lane=0;lane<numThreads;++lane)
              word_losses[lane]=ReduceSum(_loss_vec,num_topics)*c;
            if(_vali)vali_losses[blockIdx_x]+=word_losses[0];
            else train_losses[blockIdx_x]+=word_losses[0];
          }
        }
        for(int lane=0;lane<numThreads;++lane)
          for(int k=lane;k<num_topics;k+=numThreads)_gamma[k]=_new_gamma[k]+alpha[k];
      }
      for(int lane=0;lane<numThreads;++lane)gamma_sums[lane]=ReduceSum(_gamma,num_topics);
      for(int lane=0;lane<numThreads;++lane)
        for(int j=lane;j<num_topics;j+=numThreads){
          float Elogthetad=Digamma(_gamma[j])-Digamma(gamma_sums[lane]);
          _grad_alpha[j]+=Elogthetad;_new_gamma[j]*=Elogthetad;_vali_phi_sum[j]*=Elogthetad;
        }
      // Canonical completion of every Elog write before any final loss read;
      // original OMP/CUDA source omitted a readiness barrier here.
      for(int lane=0;lane<numThreads;++lane){
        train_sums[lane]=ReduceSum(_new_gamma,num_topics);
        vali_sums[lane]=ReduceSum(_vali_phi_sum,num_topics);
      }
      train_losses[blockIdx_x]+=train_sums[0];vali_losses[blockIdx_x]+=vali_sums[0];
    }
  }
}
