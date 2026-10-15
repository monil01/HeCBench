#include "../kernels.h"
#include "reference.h"
#include "independent.h"
#include <vector>

static uint64_t sourcePoints=0,mathPoints=0,arrays=0,pathChecks=0;
// CUDA source CPU control: complete cooperative cache publication before ANY
// lane consumes it; used only as a cross-model fixture, never production/oracle.
static void cudaControl(const float *subject,const float *avgs,const float *stds,float *out,
                        const float *lower_bound,const float *upper_bound,int M,int N) {
  const int blockDim=256,grids=(N-M+1+255)/256;
  std::vector<float> cache(blockDim+M);
  for(int bx=0;bx<grids;++bx) {
    int blockSize=blockDim*bx;
    for(int lid=0;lid<blockDim;++lid)
      for(int k=lid;k<blockDim+M;k+=blockDim)
        if(blockSize+k<N) cache[k]=subject[blockSize+k];
    for(int lid=0;lid<blockDim;++lid) {
      int idx=blockSize+lid;
      if(idx<N-M+1) {
        float residues=0,avg=avgs[idx],std=stds[idx];
        for(int i=0;i<M;++i) {
          float value=(cache[lid+i]-avg)/std;
          float lower=value-lower_bound[i],upper=value-upper_bound[i];
          residues+=upper*upper*(upper>0)+lower*lower*(lower<0);
        }
        out[idx]=residues;
      }
    }
  }
}
static void fixture(int m,int count,unsigned seed) {
  int n=m+count-1;
  std::vector<float> subject(n),avg(count),scale(count),lower(m),upper(m),actual(count+2,-12345),control(count);
  OracleRng rng(seed);
  for(float &v:subject) v=(static_cast<int>(rng.next()%129)-64)/16.0f;
  for(float &v:avg) v=(static_cast<int>(rng.next()%33)-16)/8.0f;
  for(float &v:scale) v=(rng.next()%3+1)/4.0f;
  for(float &v:lower) v=(static_cast<int>(rng.next()%65)-32)/8.0f;
  for(float &v:upper) v=(static_cast<int>(rng.next()%65)-32)/8.0f;
  reference(subject.data(),avg.data(),scale.data(),control.data(),lower.data(),upper.data(),m,n);
  std::vector<float> cuda(count);
  cudaControl(subject.data(),avg.data(),scale.data(),cuda.data(),lower.data(),upper.data(),m,n);
  require(memcmp(cuda.data(),control.data(),static_cast<size_t>(count)*4)==0,"all CUDA cooperative-cache source fields");
  for(int pass=0;pass<3;++pass) {
    lb_keogh_serial(subject.data(),avg.data(),scale.data(),actual.data()+1,lower.data(),upper.data(),m,n);
    require(actual.front()==-12345 && actual.back()==-12345,"output canaries/tail");
    for(int j=0;j<count;++j) {
      require(floatBits(actual[j+1])==floatBits(control[j]),"exact original source CPU float result"); ++sourcePoints;
      auto model=mathematicalCost(subject.data()+j,avg[j],scale[j],lower.data(),upper.data(),m);
      require(std::isfinite(actual[j+1]) && actual[j+1]>=0,"finite nonnegative distance");
      require(std::fabs(static_cast<long double>(actual[j+1])-model.truth)<=model.errorBound,"independent float forward-rounding bound"); ++mathPoints;
    }
    ++arrays;
  }
}

// Enumerate ALL band-constrained monotone DTW paths for tiny genuine query
// envelopes. Test-only bound law, never a replacement production algorithm.
static void paths(const std::vector<float> &s,const std::vector<float> &q,int radius,
                  int i,int j,long double cost,long double bound) {
  long double difference=static_cast<long double>(s[i])-q[j]; cost+=difference*difference;
  int n=static_cast<int>(s.size());
  if(i==n-1 && j==n-1) { require(bound<=cost,"lower bound for every valid DTW path"); ++pathChecks; return; }
  if(i+1<n && std::abs(i+1-j)<=radius) paths(s,q,radius,i+1,j,cost,bound);
  if(j+1<n && std::abs(i-j-1)<=radius) paths(s,q,radius,i,j+1,cost,bound);
  if(i+1<n && j+1<n) paths(s,q,radius,i+1,j+1,cost,bound);
}

int main() {
  static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559,"IEEE binary32 source");
  require(RAND_MAX==2147483647 && floatBits(static_cast<float>(RAND_MAX))==0x4F000000,"source libc RAND_MAX rounding");
  srand(123); OracleRng rng(123);
  for(int i=0;i<100000;++i) {
    unsigned actual=static_cast<unsigned>(rand()),expected=rng.next();
    require(actual==expected,"independent raw additive RNG");
    require(floatBits(static_cast<float>(actual)/static_cast<float>(RAND_MAX))==normalizedBits(expected),"independent float RNG rounding bits");
  }
  for(uint32_t raw : {0u,1u,2u,16777215u,16777216u,16777217u,16777219u,2147483646u,2147483647u})
    require(floatBits(static_cast<float>(raw)/static_cast<float>(RAND_MAX))==normalizedBits(raw),"RNG conversion tie/extreme fixtures");
  for(int m : {1,2,3,7,16,127,128,255,256,257})
    for(int count : {1,2,15,255,256,257,513}) fixture(m,count,m*100+count);
  // Known exact arithmetic including simultaneous hinges for inverted bounds.
  const float values[]={-2,-1,0,1,2};
  for(float lo:values) for(float hi:values) for(float v:values) {
    float a,control,avg=0,scale=1;
    lb_keogh_serial(&v,&avg,&scale,&a,&lo,&hi,1,1);
    long double truth=std::pow(std::max(0.0L,static_cast<long double>(v)-hi),2)+
                      std::pow(std::max(0.0L,static_cast<long double>(lo)-v),2);
    require(a==truth,"known single-coordinate double hinge");
    reference(&v,&avg,&scale,&control,&lo,&hi,1,1); require(floatBits(a)==floatBits(control),"known source bit parity");
    if(lo<=hi) for(float q:values) if(q>=lo && q<=hi) {
      require(a<=(v-q)*(v-q),"interval projection bound enumeration"); ++pathChecks;
    }
  }
  for(int n : {1,2,3,4}) for(int radius=0;radius<n;++radius) for(int mask=0;mask<(1<<(2*n));++mask) {
    std::vector<float> q(n),s(n),lo(n),hi(n);
    for(int i=0;i<n;++i) { q[i]=(mask>>i)&1; s[i]=(mask>>(i+n))&1; }
    for(int i=0;i<n;++i) {
      lo[i]=1; hi[i]=0;
      for(int j=std::max(0,i-radius);j<=std::min(n-1,i+radius);++j) { lo[i]=std::min(lo[i],q[j]); hi[i]=std::max(hi[i],q[j]); }
    }
    float bound,avg=0,scale=1;
    lb_keogh_serial(s.data(),&avg,&scale,&bound,lo.data(),hi.data(),n,n);
    paths(s,q,radius,0,0,0,bound);
  }
  // Preserve source exceptional IEEE multiplication (inf*0 -> NaN), rather
  // than a branch/clamp shortcut silently turning invalid inputs finite.
  float inf=std::numeric_limits<float>::infinity(),nan=std::numeric_limits<float>::quiet_NaN();
  for(float v : {0.0f,1.0f,inf,nan}) for(float scale : {0.0f,-0.0f,1.0f,1e-30f}) {
    float avg=0,lo=0,hi=1,a,b;
    lb_keogh_serial(&v,&avg,&scale,&a,&lo,&hi,1,1);
    reference(&v,&avg,&scale,&b,&lo,&hi,1,1);
    require((std::isnan(a)&&std::isnan(b)) || floatBits(a)==floatBits(b),"source nonfinite/zero-scale classification"); ++sourcePoints;
  }
  printf("Independent/source fixtures PASS arrays=%llu source_points=%llu mathematical_points=%llu enumerated_bound_paths=%llu raw_RNG_draws=100000\n",
         static_cast<unsigned long long>(arrays),static_cast<unsigned long long>(sourcePoints),
         static_cast<unsigned long long>(mathPoints),static_cast<unsigned long long>(pathChecks));
}
