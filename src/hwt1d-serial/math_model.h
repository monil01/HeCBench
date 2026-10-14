#ifndef HWT_SERIAL_MATH_MODEL_H
#define HWT_SERIAL_MATH_MODEL_H
#include <vector>
#include <algorithm>
#include <cmath>
// Test-only global-array recurrence, not the production tile/stage scheduler.
static void global_tree(const std::vector<float>&input,std::vector<float>&out,std::vector<float>&partial){
  size_t n=input.size();std::vector<float>work=input;out.assign(n,0);partial.assign(n,0);
  if(n==1){out=input;partial=input;return;}
  float normalizer=1.f/sqrtf(float(n));for(float&v:work)v*=normalizer;
  int depth=0;for(size_t length=n;length>1;length/=2){++depth;
    for(size_t i=0;i<length/2;++i){float left=work[2*i],right=work[2*i+1];out[length/2+i]=(left-right)*.7071f;work[i]=(left+right)*.7071f;}
    if(depth%9==0||length==2)std::copy(work.begin(),work.begin()+length/2,partial.begin());
  }
  out[0]=work[0];
}
// Closed-form dyadic-prefix and inverse/energy math, imports no production data
// other than observed operands/results. Handles approximate and ideal constants.
static bool mathematical_haar(const std::vector<float>&input,const std::vector<float>&out,
    size_t&checks,long double&worst){
  size_t n=input.size();if(!n||out.size()!=n||(n&(n-1)))return false;
  auto close=[&](long double a,long double b){++checks;long double e=fabsl(a-b)/std::max(1.L,fabsl(b));worst=std::max(worst,e);return std::isfinite(a)&&std::isfinite(b)&&e<=1.e-3L;};
  std::vector<long double>prefix(n+1,0);long double ein=0,eout=0;
  for(size_t i=0;i<n;++i){prefix[i+1]=prefix[i]+input[i];ein+=(long double)input[i]*input[i];eout+=(long double)out[i]*out[i];}
  long double norm=float(1.f/sqrtf(float(n))),a=float(.7071f),power=1;
  long double idealnorm=1/sqrtl((long double)n),ideal=1;
  for(size_t block=2;block<=n;block*=2){power*=a;ideal/=sqrtl(2.L);
    for(size_t i=0;i<n/block;++i){size_t start=i*block,mid=start+block/2,end=start+block;
      long double diff=2*prefix[mid]-prefix[start]-prefix[end];
      if(!close(out[n/block+i],diff*norm*power)||!close(out[n/block+i],diff*idealnorm*ideal))return false;}
  }
  if(!close(out[0],prefix[n]*norm*power)||!close(out[0],prefix[n]/n)||!close(eout,ein/n))return false;
  std::vector<long double>inverse(n);inverse[0]=out[0];
  for(size_t half=1;half<n;half*=2)for(size_t j=half;j-->0;){long double avg=inverse[j],detail=out[half+j];inverse[2*j]=(avg+detail)/(2*a);inverse[2*j+1]=(avg-detail)/(2*a);}
  for(size_t i=0;i<n;++i)if(!close(inverse[i]/norm,input[i]))return false;
  return true;
}
#endif
