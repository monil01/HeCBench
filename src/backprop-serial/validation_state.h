#ifndef BP_VALIDATION_STATE_H
#define BP_VALIDATION_STATE_H
#include "backprop.h"
#include "source_cpu.h"
#include <vector>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// Diagnostic flat representation of every actual BPNN scalar and kernel array.
struct BPRecord {
  int in,hid,out;
  std::vector<float> input,hidden,output,hd,od,target,iw,hw,ip,hp,w,old,partial;
  float eo=0,eh=0;
  std::vector<float*> ir,hr,ipr,hpr;
  BPRecord(int i,int h,int o):in(i),hid(h),out(o),input(i+1),hidden(h+1),output(o+1),
    hd(h+1),od(o+1),target(o+1),iw((size_t)(i+1)*(h+1)),hw((h+1)*(o+1)),
    ip(iw.size()),hp(hw.size()),w(iw.size()),old(iw.size()),partial((i/16)*16) {}
  BPNN view() {
    ir.resize(in+1);ipr.resize(in+1);hr.resize(hid+1);hpr.resize(hid+1);
    for(int j=0;j<=in;++j) {ir[j]=iw.data()+j*(hid+1);ipr[j]=ip.data()+j*(hid+1);}
    for(int j=0;j<=hid;++j) {hr[j]=hw.data()+j*(out+1);hpr[j]=hp.data()+j*(out+1);}
    BPNN n={in,hid,out,input.data(),hidden.data(),output.data(),hd.data(),od.data(),target.data(),
            ir.data(),hr.data(),ipr.data(),hpr.data()};
    return n;
  }
};
static void source_host(BPRecord &r) {
  BPNN n=r.view();
  SourceCPU::source_bpnn_layerforward(n.hidden_units,n.output_units,n.hidden_weights,r.hid,r.out);
  SourceCPU::source_bpnn_output_error(n.output_delta,n.target,n.output_units,r.out,&r.eo);
  SourceCPU::source_bpnn_hidden_error(n.hidden_delta,r.hid,n.output_delta,r.out,n.hidden_weights,n.hidden_units,&r.eh);
  SourceCPU::source_bpnn_adjust_weights(n.output_delta,r.out,n.hidden_units,r.hid,n.hidden_weights,n.hidden_prev_weights);
}
static void source_hidden(BPRecord &r) {
  for(int j=1;j<=r.hid;++j) {
    float sum=0.f;
    for(int k=0;k<r.in/16;++k) sum+=r.partial[k*r.hid+j-1];
    sum+=r.iw[j];
    r.hidden[j]=float(1.0/(1.0+exp(-sum)));
  }
}
static void source_production(BPRecord &r) {
  r.w=r.iw;r.old=r.ip;
  SourceCPU::source_kernel_layerforward_ref(r.input.data(),r.w.data(),r.partial.data(),r.in/16,r.hid);
  source_hidden(r);source_host(r);
  r.w=r.iw;
  SourceCPU::source_adjust_cuda(r.input.data(),r.w.data(),r.hd.data(),r.old.data(),r.in/16,r.hid);
}
static void source_native_reference(BPRecord &r,const BPRecord &initial) {
  // Preserve source native checker: use already-updated net hidden weights;
  // restore original flattened weights/momentum and bias-update every block.
  r.w=initial.iw;r.old=initial.ip;
  SourceCPU::source_kernel_layerforward_ref(r.input.data(),r.w.data(),r.partial.data(),r.in/16,r.hid);
  source_hidden(r);source_host(r);
  r.w=initial.iw;
  std::vector<float> temporary_old=initial.ip;
  SourceCPU::source_kernel_adjust_weights_ref(r.input.data(),r.w.data(),r.hd.data(),temporary_old.data(),r.in/16,r.hid);
}

// Independent glibc TYPE_3 additive RNG, Park-Miller seeding and344 warmup.
// No call to production rand/srand, initialization or loader.
struct BPRng {
  uint32_t state[344];uint64_t position=344;
  BPRng() {
    state[0]=7;
    for(int i=1;i<=30;++i)state[i]=(uint32_t)((16807LL*state[i-1])%2147483647LL);
    for(int i=31;i<=33;++i)state[i]=state[i-31];
    for(int i=34;i<344;++i)state[i]=state[i-31]+state[i-3];
  }
  uint32_t next() {
    uint32_t value=state[(position-31)%344]+state[(position-3)%344];
    state[position%344]=value;++position;return value>>1;
  }
  float uniform() {return (float)next()/(float)2147483647;}
};
static BPRecord independent_initial(int in) {
  BPRecord r(in,16,1);BPRng rng;
  for(float &v:r.iw)v=rng.uniform();
  for(float &v:r.hw)v=rng.uniform();
  for(int i=1;i<=in;++i)r.input[i]=rng.uniform();
  for(float &v:r.target)v=0.1f;
  r.w=r.iw;r.old=r.ip;
  return r;
}
#endif
