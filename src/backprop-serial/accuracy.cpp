#include "kernels.h"
#include "training.h"
#include "validation_checks.h"
#include "math_oracle.h"
#include <limits>

static BPRecord run_production(BPRecord initial) {
  BPRecord actual=initial;
  BPNN n=actual.view();
  actual.w=actual.iw;
  float *old=production_train(&n,actual.w.data(),actual.ip.data(),actual.partial.data(),&actual.eo,&actual.eh);
  memcpy(actual.old.data(),old,actual.old.size()*sizeof(float));free(old);
  return actual;
}
static void device_fixture(int in,bool nonzero) {
  BPRecord initial=independent_initial(in);
  if(nonzero) {
    for(int i=0;i<=in;++i)for(int j=0;j<=16;++j) {
      size_t k=(size_t)i*17+j;
      initial.iw[k]=((int)(k%17)-8)/128.f;
      initial.ip[k]=((int)(k%11)-5)/64.f;
    }
    for(size_t i=0;i<initial.hw.size();++i) {initial.hw[i]=((int)(i%7)-3)/32.f;initial.hp[i]=((int)(i%5)-2)/32.f;}
    initial.w=initial.iw;initial.old=initial.ip;
  }
  BPRecord actual=run_production(initial),expected=initial;
  source_production(expected);compare_record(actual,expected);
  MathPass mathematical=math_pass(initial);check_math(initial,actual,mathematical);
}

static void reduction_fixtures() {
  for(int in: {16,32,48})for(int row=0;row<16;++row) {
    BPRecord r(in,16,1);r.input.assign(in+1,1.f);
    for(int by=0;by<in/16;++by)for(int h=1;h<=16;++h)
      r.iw[(by*16+row+1)*17+h]=(h+by)/16.f;
    r.w=r.iw;
    forward_teams(r.input.data(),r.w.data(),r.partial.data(),in,16);
    for(int by=0;by<in/16;++by)for(int local=0;local<16;++local)for(int h=1;h<=16;++h) {
      int range=local?(local&-local):16;
      float expected=(row>=local && row<local+range)?2.f*(h+by)/16.f:0.f;
      bp_require(r.w[(by*16+local+1)*17+h]==expected,"known every shared-tree subtree/basis row doubled at stride1");
    }
    for(int by=0;by<in/16;++by)for(int h=1;h<=16;++h)
      bp_require(r.partial[by*16+h-1]==2.f*(h+by)/16.f,"known all block/column reduction publications");
  }
  // Native source arithmetic is FP32, not widened to agree with real sums.
  BPRecord r(16,16,1);r.input.assign(17,1.f);
  r.iw[17+1]=1e20f;r.iw[2*17+1]=1.f;r.iw[3*17+1]=-1e20f;
  r.w=r.iw;forward_teams(r.input.data(),r.w.data(),r.partial.data(),16,16);
  bp_require(r.partial[0]==0.f,"literal FP32 cancellation probe preserves source lost unit");
  printf("DIAGNOSTIC FP32 tree cancellation: actual0, exact real2 (not a widened production/tolerance workaround)\n");
}

static void finite_differences() {
  BPRecord initial(3,2,2);
  for(int i=1;i<=3;++i)initial.input[i]=i/4.f;
  for(size_t k=0;k<initial.iw.size();++k){initial.iw[k]=((int)k-5)/32.f;initial.ip[k]=((int)(k%3)-1)/64.f;}
  for(size_t k=0;k<initial.hw.size();++k){initial.hw[k]=((int)k-4)/32.f;initial.hp[k]=((int)(k%3)-1)/64.f;}
  initial.target[1]=.1f;initial.target[2]=.8f;
  BPRecord actual=initial;BPNN n=actual.view();
  bpnn_train(&n,&actual.eo,&actual.eh);
  MathPass dense=math_pass(initial,NULL,1);
  for(int h=0;h<=initial.hid;++h) {
    math_near(actual.hidden[h],dense.h[h],"CPU multi-output independent hidden activation");
    math_near(actual.hd[h],dense.hd[h],"CPU multi-output independent hidden delta");
  }
  for(int j=0;j<=initial.out;++j) {
    math_near(actual.output[j],dense.o[j],"CPU multi-output independent output activation");
    math_near(actual.od[j],dense.od[j],"CPU multi-output independent output delta");
  }
  math_near(actual.eo,dense.eo,"CPU independent absolute output error");
  math_near(actual.eh,dense.eh,"CPU independent absolute hidden error");
  for(size_t k=0;k<actual.hw.size();++k) {
    math_near(actual.hw[k],dense.hw[k],"CPU independent output-weight update");
    math_near(actual.hp[k],dense.hp[k],"CPU independent output-momentum update");
  }
  for(int i=0;i<=initial.in;++i)for(int j=1;j<=initial.hid;++j) {
    int k=i*(initial.hid+1)+j;
    long double fd=finite_difference(initial,1,0,k);
    long double observed=(actual.iw[k]-initial.iw[k]-(long double)MOMENTUM*initial.ip[k])/ETA;
    bp_require(fabsl(observed+fd)<1e-5L,"CPU training all input weight/bias finite differences plus momentum");
  }
  for(int i=0;i<=initial.hid;++i)for(int j=1;j<=initial.out;++j) {
    int k=i*(initial.out+1)+j;
    long double fd=finite_difference(initial,1,1,k);
    long double observed=(actual.hw[k]-initial.hw[k]-(long double)MOMENTUM*initial.hp[k])/ETA;
    bp_require(fabsl(observed+fd)<1e-5L,"CPU training all hidden/output weights finite differences plus momentum");
  }
  BPRecord native(16,16,1);
  for(int i=1;i<=16;++i)native.input[i]=.5f;
  for(int h=1;h<=16;++h)native.hw[h*2+1]=.25f;
  native.hw[1]=-2.f;native.target[1]=.1f;
  BPRecord trained=run_production(native);
  for(int i=0;i<=16;++i)for(int h=1;h<=16;++h) {
    int k=i*17+h;long double fd=finite_difference(native,2,0,k);
    long double observed=(trained.w[k]-native.iw[k])/ETA;
    bp_require(fabsl(observed+(i?fd/2:fd))<1e-6L,"device source half nonbias gradient vs true doubled-network finite differences");
    if(i)bp_require(fabsl(observed+fd)>1e-3L,"device missing factor2 is reported, NOT claimed true gradient");
  }
  for(int h=0;h<=16;++h) {
    int k=h*2+1;long double fd=finite_difference(native,2,1,k);
    long double observed=(trained.hw[k]-native.hw[k])/ETA;
    bp_require(fabsl(observed+fd)<1e-6L,"device hidden/output layer gradient finite differences");
  }
  printf("DIAGNOSTIC source device nonbias input gradient is half true doubled-network derivative; source arithmetic retained\n");
}

int main() {
  for(int i=0;i<=100;++i) {
    float x=(i-50)/4.f;
    bp_require(fabsl(squash(x)-logistic(x))<1e-6L,"independent known sigmoid");
  }
  reduction_fixtures();finite_differences();
  for(int in: {16,32,48,64,80,256,1024}) {device_fixture(in,false);device_fixture(in,true);}
  // Original full shape in component accuracy; not another native main run.
  device_fixture(65536,false);
  printf("PASS %llu source/known/gradient/momentum/reduction/math checks; %llu exact finite state values\n",bp_checks,bp_values);
}
