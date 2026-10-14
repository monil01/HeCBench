/*
 * Kernels for Expectation Maximization with Gaussian Mixture Models
 *
 */


#ifndef _TEMPLATE_KERNEL_H_
#define _TEMPLATE_KERNEL_H_

#include "gaussian.h"

// Inverts an NxN matrix 'data' stored as a 1D array in-place
// 'actualsize' is N
// Computes the log of the determinant of the origianl matrix in the process
void invert(float* data, int actualsize, float* log_determinant)  {
  int maxsize = actualsize;
  int n = actualsize;

  *log_determinant = 0.0;

  // sanity check        
  if (actualsize == 1) {
    *log_determinant = logf(data[0]);
    data[0] = 1.f / data[0];
  } else {

    for (int i=1; i < actualsize; i++) data[i] /= data[0]; // normalize row 0
    for (int i=1; i < actualsize; i++)  { 
      for (int j=i; j < actualsize; j++)  { // do a column of L
        float sum = 0.0;
        for (int k = 0; k < i; k++)  
          sum += data[j*maxsize+k] * data[k*maxsize+i];
        data[j*maxsize+i] -= sum;
      }
      if (i == actualsize-1) continue;
      for (int j=i+1; j < actualsize; j++)  {  // do a row of U
        float sum = 0.0;
        for (int k = 0; k < i; k++)
          sum += data[i*maxsize+k]*data[k*maxsize+j];
        data[i*maxsize+j] = 
          (data[i*maxsize+j]-sum) / data[i*maxsize+i];
      }
    }

    for(int i=0; i<actualsize; i++) {
      *log_determinant += logf(fabs(data[i*n+i]));
    }

    for ( int i = 0; i < actualsize; i++ )  // invert L
      for ( int j = i; j < actualsize; j++ )  {
        float x = 1.f;
        if ( i != j ) {
          x = 0.0;
          for ( int k = i; k < j; k++ ) 
            x -= data[j*maxsize+k]*data[k*maxsize+i];
        }
        data[j*maxsize+i] = x / data[j*maxsize+j];
      }
    for ( int i = 0; i < actualsize; i++ )   // invert U
      for ( int j = i; j < actualsize; j++ )  {
        if ( i == j ) continue;
        float sum = 0.0;
        for ( int k = i; k < j; k++ )
          sum += data[k*maxsize+j]*( (i==k) ? 1.f : data[i*maxsize+k] );
        data[i*maxsize+j] = -sum;
      }
    for ( int i = 0; i < actualsize; i++ )   // final inversion
      for ( int j = 0; j < actualsize; j++ )  {
        float sum = 0.0;
        for ( int k = ((i>j)?i:j); k < actualsize; k++ )  
          sum += ((j==k)?1.f:data[j*maxsize+k])*data[k*maxsize+i];
        data[j*maxsize+i] = sum;
      }
  }
}


// Each logical lane reads the entire previous barrier stage before any commit.
static float xor_sum(float* lanes, int count) {
  float next[NUM_THREADS_MSTEP];
  for (int bit=count>>1; bit; bit>>=1) {
    for (int tid=0; tid<count; ++tid) next[tid]=lanes[tid]+lanes[tid^bit];
    for (int tid=0; tid<count; ++tid) lanes[tid]=next[tid];
  }
  return lanes[0];
}

static void seed_source(const float* data, clusters_t& s,int D,int K,int N) {
  float means[NUM_DIMENSIONS], variances[NUM_DIMENSIONS];
  for (int tid=0; tid<D; ++tid) {
    means[tid]=0.f;
    for (int e=0;e<N;++e) means[tid]+=data[e*D+tid];
    means[tid]/=(float)N;
  }
  for (int tid=0;tid<D;++tid) {
    variances[tid]=0.f;
    for (int e=0;e<N;++e) variances[tid]+=data[e*D+tid]*data[e*D+tid];
    variances[tid]/=(float)N;
    variances[tid]-=means[tid]*means[tid];
  }
  float total=0.f;
  for (int d=0;d<D;++d) total+=variances[d];
  float avgvar=total/(float)D;
  float seed=K>1 ? (N-1.0f)/(K-1.0f) : 0.f;
  for (int c=0;c<K;++c) {
    for (int tid=0;tid<NUM_THREADS_MSTEP;++tid) {
      if (tid<D) s.means[c*D+tid]=data[(int)(c*seed)*D+tid];
      for (int i=tid;i<D*D;i+=NUM_THREADS_MSTEP)
        s.R[c*D*D+i]=(i/D==i%D)?1.f:0.f;
    }
    s.pi[c]=1.f/(float)K;
    s.N[c]=(float)N/(float)K;
    s.avgvar[c]=avgvar/COVARIANCE_DYNAMIC_RANGE;
  }
}

static void constants_source(clusters_t& s,int D,int K) {
  for (int bid=0;bid<K;++bid) {
    float matrix[NUM_DIMENSIONS*NUM_DIMENSIONS], determinant;
    for (int tid=0;tid<NUM_THREADS_MSTEP;++tid)
      for (int i=tid;i<D*D;i+=NUM_THREADS_MSTEP) matrix[i]=s.R[bid*D*D+i];
#if DIAG_ONLY
    determinant=1.f;
    for (int d=0;d<D;++d) {
      determinant*=matrix[d*D+d];
      matrix[d*D+d]=1.f/matrix[d*D+d];
    }
    determinant=logf(determinant);
#else
    invert(matrix,D,&determinant);
#endif
    for (int tid=0;tid<NUM_THREADS_MSTEP;++tid)
      for (int i=tid;i<D*D;i+=NUM_THREADS_MSTEP) s.Rinv[bid*D*D+i]=matrix[i];
    s.constant[bid]=-D*0.5f*logf(2.0f*PI)-0.5f*determinant;
    if (bid==0) {
      float sum=0.f;
      for (int i=0;i<K;++i) sum+=s.N[i];
      for (int tid=0;tid<NUM_THREADS_MSTEP;++tid)
        for (int i=tid;i<K;i+=NUM_THREADS_MSTEP)
          s.pi[i]=s.N[i]<0.5f ? 1e-10 : s.N[i]/sum;
    }
  }
}

static float estep_source(const float* data,clusters_t& s,int D,int K,int N) {
  int span=N/NUM_BLOCKS;
  span-=span%16;
  // Complete shared-parameter loads precede every block's event body.
  for (int c=0;c<K;++c) for (int block=0;block<NUM_BLOCKS;++block) {
    float means[NUM_DIMENSIONS], inverse[NUM_DIMENSIONS*NUM_DIMENSIONS];
    for (int tid=0;tid<NUM_THREADS_ESTEP;++tid) {
      if (tid<D) means[tid]=s.means[c*D+tid];
      for (int i=tid;i<D*D;i+=NUM_THREADS_ESTEP) inverse[i]=s.Rinv[c*D*D+i];
    }
    const int end=block==NUM_BLOCKS-1 ? N : (block+1)*span;
    for (int tid=0;tid<NUM_THREADS_ESTEP;++tid)
      for (int e=block*span+tid;e<end;e+=NUM_THREADS_ESTEP) {
        float like=0.f;
#if DIAG_ONLY
        for (int j=0;j<D;++j)
          like+=(data[j*N+e]-means[j])*(data[j*N+e]-means[j])*inverse[j*D+j];
#else
        for (int i=0;i<D;++i) for (int j=0;j<D;++j)
          like+=(data[i*N+e]-means[i])*(data[j*N+e]-means[j])*inverse[i*D+j];
#endif
        s.memberships[c*N+e]=-0.5f*like+s.constant[c]+logf(s.pi[c]);
      }
  }
  float likelihoods[NUM_BLOCKS];
  for (int bid=0;bid<NUM_BLOCKS;++bid) {
    float lanes[NUM_THREADS_ESTEP];
    const int end=bid==NUM_BLOCKS-1 ? N : (bid+1)*span;
    for (int tid=0;tid<NUM_THREADS_ESTEP;++tid) {
      float thread_likelihood=0.f;
      for (int e=bid*span+tid;e<end;e+=NUM_THREADS_ESTEP) {
        float maximum=s.memberships[e];
        for (int c=1;c<K;++c) maximum=fmaxf(maximum,s.memberships[c*N+e]);
        float denominator=0.f;
        for (int c=0;c<K;++c) denominator+=expf(s.memberships[c*N+e]-maximum);
        denominator=maximum+logf(denominator);
        thread_likelihood+=denominator;
        for (int c=0;c<K;++c) s.memberships[c*N+e]=expf(s.memberships[c*N+e]-denominator);
      }
      lanes[tid]=thread_likelihood;
    }
    likelihoods[bid]=xor_sum(lanes,NUM_THREADS_ESTEP);
  }
  float likelihood=0.f;
  for (int bid=0;bid<NUM_BLOCKS;++bid) likelihood+=likelihoods[bid];
  return likelihood;
}

static void mstep_source(const float* data,clusters_t& s,int D,int K,int N) {
  // Source count, weighted means, covariance, host normalization: separate launches.
  for (int c=0;c<K;++c) {
    float lanes[NUM_THREADS_MSTEP];
    for (int tid=0;tid<NUM_THREADS_MSTEP;++tid) {
      float sum=0.f;
      for (int e=tid;e<N;e+=NUM_THREADS_MSTEP) sum+=s.memberships[c*N+e];
      lanes[tid]=sum;
    }
    s.N[c]=xor_sum(lanes,NUM_THREADS_MSTEP);
    s.pi[c]=s.N[c];
  }
  for (int c=0;c<K;++c) for (int d=0;d<D;++d) {
    float lanes[NUM_THREADS_MSTEP];
    for (int tid=0;tid<NUM_THREADS_MSTEP;++tid) {
      float sum=0.f;
      for (int e=tid;e<N;e+=NUM_THREADS_MSTEP) sum+=data[d*N+e]*s.memberships[c*N+e];
      lanes[tid]=sum;
    }
    s.means[c*D+d]=xor_sum(lanes,NUM_THREADS_MSTEP);
  }
  for (int c=0;c<K;++c) for (int d=0;d<D;++d)
    s.means[c*D+d]=s.N[c]>0.5f ? s.means[c*D+d]/s.N[c] : 0.f;
  // OMP source uses one team per active cluster/lower-triangle entry.
  // CUDA cov2 groups six identical independent accumulations; never read its undefined padded lanes.
  for (int c=0;c<K;++c) for (int row=0;row<D;++row) for (int col=0;col<=row;++col) {
    float value=0.f;
#if DIAG_ONLY
    if (row==col)
#endif
    {
      float lanes[NUM_THREADS_MSTEP];
      for (int tid=0;tid<NUM_THREADS_MSTEP;++tid) {
        float sum=0.f;
        for (int e=tid;e<N;e+=NUM_THREADS_MSTEP)
          sum+=(data[row*N+e]-s.means[c*D+row])*(data[col*N+e]-s.means[c*D+col])*s.memberships[c*N+e];
        lanes[tid]=sum;
      }
      value=xor_sum(lanes,NUM_THREADS_MSTEP);
      if (row==col) value+=s.avgvar[c];
    }
    s.R[c*D*D+row*D+col]=value;
    s.R[c*D*D+col*D+row]=value;
  }
  for (int c=0;c<K;++c) for (int row=0;row<D;++row) for (int col=0;col<D;++col) {
    float& value=s.R[c*D*D+row*D+col];
    if (s.N[c]>0.5f) value/=s.N[c];
    else value=row==col?1.f:0.f;
  }
}
#endif
