#ifndef PARTICLEFILTER_SCALAR_KERNELS_H
#define PARTICLEFILTER_SCALAR_KERNELS_H
#include <stdint.h>
static_assert(sizeof(int)==4,"source RNG requires 32-bit int");
static_assert(BLOCK_SIZE>0 && (BLOCK_SIZE&(BLOCK_SIZE-1))==0,"source reduction requires power-of-two team size");

// Define the original accelerator/GCC two's-complement wrapped LCG arithmetic,
// then SIGNED remainder. This is not the different positive-modulus LCG.
static int lcg_step(int state) {
  uint32_t bits=uint32_t(A)*uint32_t(state)+uint32_t(C);
  int64_t signed_value=bits<=uint32_t(INT_MAX)?int64_t(bits):int64_t(bits)-INT64_C(4294967296);
  return int(signed_value % M);
}
static void likelihood_phase(float *arrayX,float *arrayY,const float *xj,const float *yj,
    int *ind,const int *objxy,float *likelihood,const unsigned char *I,float *weights,
    int *seed,float *partial_sums,int Nparticles,int countOnes,int IszY,int Nfr,int k,int max_size) {
  int num_blocks=(Nparticles+BLOCK_SIZE-1)/BLOCK_SIZE;
  for (int block_id=0;block_id<num_blocks;++block_id) {
    for (int thread_id=0;thread_id<BLOCK_SIZE;++thread_id) {
      int i=block_id*BLOCK_SIZE+thread_id;
      if (i<Nparticles) {
        arrayX[i]=xj[i];arrayY[i]=yj[i];weights[i]=1.0f/((float)Nparticles);
        seed[i]=lcg_step(seed[i]);float u=fabsf(seed[i]/((float)M));
        seed[i]=lcg_step(seed[i]);float v=fabsf(seed[i]/((float)M));
        arrayX[i]+=1.0f+5.0f*(sqrtf(-2.0f*logf(u))*cosf(2.0f*PI*v));
        seed[i]=lcg_step(seed[i]);u=fabsf(seed[i]/((float)M));
        seed[i]=lcg_step(seed[i]);v=fabsf(seed[i]/((float)M));
        arrayY[i]+=-2.0f+2.0f*(sqrtf(-2.0f*logf(u))*cosf(2.0f*PI*v));
        // Source postincrement rounding returns the old integer: truncation.
        for (int y=0;y<countOnes;++y) {
          int iX=arrayX[i],iY=arrayY[i];
          int rnd_iX=(arrayX[i]-iX)<.5f?iX:iX++;
          int rnd_iY=(arrayY[i]-iY)<.5f?iY:iY++;
          int indX=rnd_iX+objxy[y*2+1],indY=rnd_iY+objxy[y*2];
          int64_t address=int64_t(indX)*IszY*Nfr+int64_t(indY)*Nfr+k;
          if (address<0) address=-address;
          ind[i*countOnes+y]=address>=max_size?0:int(address);
        }
        float likelihoodSum=0.0f;
        for (int x=0;x<countOnes;++x)
          likelihoodSum+=((I[ind[i*countOnes+x]]-100)*(I[ind[i*countOnes+x]]-100)-
                         (I[ind[i*countOnes+x]]-228)*(I[ind[i*countOnes+x]]-228))/50.0f;
        likelihood[i]=likelihoodSum/countOnes-SCALE_FACTOR;
      }
    }
  }
  // A common exponential scale cancels in normalized probabilities. Complete
  // likelihoods first, so valid small likelihoods cannot all underflow to zero
  // (nor can large likelihoods overflow) before the original reduction.
  float maximum=likelihood[0];
  for (int i=1;i<Nparticles;++i)
    if (likelihood[i]>maximum) maximum=likelihood[i];
  for (int block_id=0;block_id<num_blocks;++block_id) {
    float weights_local[BLOCK_SIZE];
    for (int thread_id=0;thread_id<BLOCK_SIZE;++thread_id) {
      int i=block_id*BLOCK_SIZE+thread_id;
      if (i<Nparticles) weights[i]=weights[i]*expf(likelihood[i]-maximum);
      weights_local[thread_id]=i<Nparticles?weights[i]:0.f;
    }
    // ALL lanes complete before EACH source reduction barrier.
    for (unsigned s=BLOCK_SIZE/2;s>0;s>>=1)
      for (unsigned thread_id=0;thread_id<s;++thread_id)
        weights_local[thread_id]+=weights_local[thread_id+s];
    partial_sums[block_id]=weights_local[0];
  }
}
static void sum_phase(float *partial_sums,int Nparticles) {
  float sum=0;int num_blocks=(Nparticles+BLOCK_SIZE-1)/BLOCK_SIZE;
  for (int x=0;x<num_blocks;++x) sum+=partial_sums[x];
  partial_sums[0]=sum;
}
static void normalize_phase(float *weights,const float *partial_sums,float *CDF,float *u,int *seed,int Nparticles) {
  float sumWeights=partial_sums[0];
  // A real global phase boundary: all teams' weights BEFORE the serial CDF.
  // Original GPU has only a workgroup barrier here (cross-team race).
  for (int i=0;i<Nparticles;++i) weights[i]=weights[i]/sumWeights;
  CDF[0]=weights[0];
  for (int x=1;x<Nparticles;++x) CDF[x]=weights[x]+CDF[x-1];
  seed[0]=lcg_step(seed[0]);float p=fabsf(seed[0]/((float)M));
  seed[0]=lcg_step(seed[0]);float q=fabsf(seed[0]/((float)M));
  u[0]=(1.0f/((float)Nparticles))*(sqrtf(-2.0f*logf(p))*cosf(2.0f*PI*q));
  float u1=u[0];
  for (int i=0;i<Nparticles;++i) u[i]=u1+i/((float)Nparticles);
}
static void resample_phase(const float *arrayX,const float *arrayY,const float *CDF,
                           const float *u,float *xj,float *yj,int Nparticles) {
  // Intentionally retain original naive, per-particle FROM-ZERO linear search.
  // No binary search, shared cursor, integer CDF, prefix reorder or work collapse.
  for (int i=0;i<Nparticles;++i) {
    int index=-1;
    for (int x=0;x<Nparticles;++x) {
      if (CDF[x]>=u[i]) {index=x;break;}
    }
    if (index==-1) index=Nparticles-1;
    xj[i]=arrayX[index];yj[i]=arrayY[index];
  }
}
#endif
