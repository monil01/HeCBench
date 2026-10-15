#ifndef BP_VALIDATION_CHECKS_H
#define BP_VALIDATION_CHECKS_H
#include "validation_state.h"
#include <algorithm>
static unsigned long long bp_checks=0,bp_values=0;
static void bp_require(bool ok,const char *what) {
  ++bp_checks;
  if(!ok){fprintf(stderr,"FAIL %s after%llu checks\n",what,bp_checks);exit(1);}
}
static void compare_array(const std::vector<float> &a,const std::vector<float> &b,const char *name) {
  bp_require(a.size()==b.size(),"source array shape");
  for(size_t i=0;i<a.size();++i) {
    bp_require(std::isfinite(a[i]),"all actual array values finite");
    if(memcmp(&a[i],&b[i],sizeof(float))) {
      fprintf(stderr,"array%s index%zu actual%.9g expected%.9g\n",name,i,a[i],b[i]);
      bp_require(false,"source FP32 bitwise exact");
    }
    bp_require(true,"source FP32 bitwise exact");++bp_values;
  }
}
static void compare_record(const BPRecord &a,const BPRecord &b) {
  bp_require(a.in==b.in && a.hid==b.hid && a.out==b.out,"source record dimensions");
  compare_array(a.input,b.input,"input");compare_array(a.hidden,b.hidden,"hidden");
  compare_array(a.output,b.output,"output");compare_array(a.hd,b.hd,"hidden_delta");
  compare_array(a.od,b.od,"output_delta");compare_array(a.target,b.target,"target");
  compare_array(a.iw,b.iw,"net_input_weights");compare_array(a.hw,b.hw,"hidden_weights");
  compare_array(a.ip,b.ip,"host_input_momentum");compare_array(a.hp,b.hp,"hidden_momentum");
  compare_array(a.w,b.w,"device_flat_input_weights");compare_array(a.old,b.old,"device_momentum");
  compare_array(a.partial,b.partial,"all_block_partial_sums");
  bp_require(std::isfinite(a.eo)&&std::isfinite(a.eh) &&
             memcmp(&a.eo,&b.eo,4)==0 && memcmp(&a.eh,&b.eh,4)==0,"exact source absolute delta error sums");
}

static BPRecord read_record(FILE *f,int in,int hid,int out,unsigned phase) {
  BPRecord r(in,hid,out);uint32_t tag;
  bp_require(fread(&tag,sizeof(tag),1,f)==1 && tag==phase,"actual phase publication order");
  std::vector<float> *arrays[]={&r.input,&r.hidden,&r.output,&r.hd,&r.od,&r.target,&r.iw,&r.hw,&r.ip,&r.hp,&r.w,&r.old,&r.partial};
  for(auto p:arrays)bp_require(fread(p->data(),sizeof(float),p->size(),f)==p->size(),"complete actual state array");
  bp_require(fread(&r.eo,4,1,f)==1 && fread(&r.eh,4,1,f)==1,"actual error scalars");
  return r;
}
#endif
