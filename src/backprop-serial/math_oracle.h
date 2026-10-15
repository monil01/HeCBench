#ifndef BP_MATH_ORACLE_H
#define BP_MATH_ORACLE_H
#include "validation_state.h"
#include "validation_checks.h"
#include <cmath>

// Diagnostic mathematics only: direct long-double affine sums and analytic
// sigmoid/chain rule, no tile/tree or production/source-CPU helper calls.
static long double logistic(long double z) {return 1/(1+expl(-z));}
struct MathPass {
  std::vector<long double> h,o,hd,od,hw,hp;
  long double eo=0,eh=0;
};
static MathPass math_pass(const BPRecord &initial,const MathPass *prior=NULL,int scale=2) {
  MathPass m;
  m.h.resize(initial.hid+1);m.o.resize(initial.out+1);m.hd.resize(initial.hid+1);m.od.resize(initial.out+1);
  if(prior){m.hw=prior->hw;m.hp=prior->hp;}
  else {m.hw.assign(initial.hw.begin(),initial.hw.end());m.hp.assign(initial.hp.begin(),initial.hp.end());}
  m.h[0]=1;
  for(int j=1;j<=initial.hid;++j) {
    long double sum=initial.iw[j];
    for(int i=1;i<=initial.in;++i)sum+=(long double)scale*initial.iw[i*(initial.hid+1)+j]*initial.input[i];
    m.h[j]=logistic(sum);
  }
  for(int j=1;j<=initial.out;++j) {
    long double sum=0;
    for(int h=0;h<=initial.hid;++h)sum+=m.hw[h*(initial.out+1)+j]*m.h[h];
    m.o[j]=logistic(sum);
    m.od[j]=m.o[j]*(1-m.o[j])*(initial.target[j]-m.o[j]);m.eo+=fabsl(m.od[j]);
  }
  for(int h=1;h<=initial.hid;++h) {
    long double sum=0;
    for(int j=1;j<=initial.out;++j)sum+=m.od[j]*m.hw[h*(initial.out+1)+j];
    m.hd[h]=m.h[h]*(1-m.h[h])*sum;m.eh+=fabsl(m.hd[h]);
  }
  for(int j=1;j<=initial.out;++j)for(int h=0;h<=initial.hid;++h) {
    int k=h*(initial.out+1)+j;
    long double change=(long double)ETA*m.od[j]*m.h[h]+(long double)MOMENTUM*m.hp[k];
    m.hw[k]+=change;m.hp[k]=change;
  }
  return m;
}
static void math_near(float actual,long double expected,const char *what) {
  bp_require(std::isfinite(actual) && fabsl(actual-expected)<1e-3L,what);
}
static void check_math(const BPRecord &initial,const BPRecord &actual,const MathPass &m,bool native_ref=false) {
  for(int h=0;h<=initial.hid;++h) {math_near(actual.hidden[h],m.h[h],"independent hidden sigmoid");math_near(actual.hd[h],m.hd[h],"independent hidden chain delta");}
  for(int j=0;j<=initial.out;++j) {math_near(actual.output[j],m.o[j],"independent output sigmoid");math_near(actual.od[j],m.od[j],"independent output chain delta");}
  math_near(actual.eo,m.eo,"independent absolute output error sum");math_near(actual.eh,m.eh,"independent absolute hidden error sum");
  for(size_t k=0;k<actual.hw.size();++k) {math_near(actual.hw[k],m.hw[k],"independent hidden weight update");math_near(actual.hp[k],m.hp[k],"independent hidden momentum update");}
  for(int block=0;block<initial.in/16;++block)for(int h=1;h<=initial.hid;++h) {
    long double partial=0;
    for(int i=block*16+1;i<=block*16+16;++i)partial+=2.L*initial.iw[i*(initial.hid+1)+h]*initial.input[i];
    math_near(actual.partial[block*initial.hid+h-1],partial,"independent source doubled block dot product");
  }
  for(int row=0;row<=initial.in;++row)for(int h=0;h<=initial.hid;++h) {
    size_t k=(size_t)row*(initial.hid+1)+h;
    long double w=initial.iw[k],old=initial.ip[k];
    if(h) {
      long double gradient_term=(long double)ETA*m.hd[h]*(row?initial.input[row]:1.L);
      int repeats=native_ref && row==0 ? initial.in/16 : 1;
      for(int repeat=0;repeat<repeats;++repeat) {long double d=gradient_term+(long double)MOMENTUM*old;w+=d;old=d;}
    }
    math_near(actual.w[k],w,"independent every actual input-weight momentum formula");
    math_near(actual.old[k],native_ref?initial.ip[k]:old,"independent every device/host momentum scalar");
  }
}

// Independent scalar loss for finite differences. scale=1 is original CPU
// training,scale=2 is source device self-add tree. Never calls source helpers.
static long double independent_loss(const BPRecord &r,int scale,int which=-1,int index=-1,long double perturb=0) {
  std::vector<long double> hidden(r.hid+1);hidden[0]=1;
  for(int j=1;j<=r.hid;++j) {
    long double sum=0;
    for(int i=0;i<=r.in;++i) {int k=i*(r.hid+1)+j;long double w=r.iw[k]+(which==0 && index==k?perturb:0);
      sum+=w*(i?scale*(long double)r.input[i]:1.L);}
    hidden[j]=logistic(sum);
  }
  long double loss=0;
  for(int j=1;j<=r.out;++j) {
    long double sum=0;
    for(int h=0;h<=r.hid;++h) {int k=h*(r.out+1)+j;sum+=(r.hw[k]+(which==1 && index==k?perturb:0))*hidden[h];}
    long double difference=logistic(sum)-r.target[j];loss+=difference*difference/2;
  }
  return loss;
}
static long double finite_difference(const BPRecord &r,int scale,int which,int index) {
  const long double step=1e-5L;
  return (independent_loss(r,scale,which,index,step)-independent_loss(r,scale,which,index,-step))/(2*step);
}
#endif
