// Test only: compile actual read-only OMP CPU helper without OpenMP enabled.
// Renamed original driver is NEVER called; no target/offload runtime required.
#define main original_unused_driver
#include "../lombscargle-omp/main.cpp"
#undef main
#include "lomb.hpp"
void source_original(int nx,int nf,const float* x,const float* y,const float* f,float* p,float scale){lombscargle_cpu(nx,nf,x,y,f,p,scale);}
void source_inputs(Config c,float* x,float* y,float* f){
  const int x_shape=c.nx,freqs_shape=c.nf;
  const float A=2.f,w=1.0f,phi=1.57f;
  for(int i=0;i<x_shape;i++)x[i]=0.01f+i*(31.4f-0.01f)/x_shape;
  for(int i=0;i<x_shape;i++)y[i]=A*sinf(w*x[i]+phi);
  for(int i=0;i<freqs_shape;i++)f[i]=0.01f+i*(10.f-0.01f)/freqs_shape;
}
// Literal original point body; test-only state export added after result.
void source_states(int x_shape,int freqs_shape,const float* x,const float* y,
                   const float* freqs,float* pgram,float y_dot,State* state){
  for(int tid=0;tid<freqs_shape;tid++){
    float freq=freqs[tid];
    float xc=0;
    float xs=0;
    float cc=0;
    float ss=0;
    float cs=0;
    float c;
    float s;
    for(int j=0;j<x_shape;j++){
      sincosf(freq*x[j],&s,&c);
      xc+=y[j]*c;
      xs+=y[j]*s;
      cc+=c*c;
      ss+=s*s;
      cs+=c*s;
    }
    float c_tau;
    float s_tau;
    float tau=atan2f(2.0f*cs,cc-ss)/(2.0f*freq);
    sincosf(freq*tau,&s_tau,&c_tau);
    float c_tau2=c_tau*c_tau;
    float s_tau2=s_tau*s_tau;
    float cs_tau=2.0f*c_tau*s_tau;
    pgram[tid]=(0.5f*(((c_tau*xc+s_tau*xs)*(c_tau*xc+s_tau*xs)/
              (c_tau2*cc+cs_tau*cs+s_tau2*ss))+
            ((c_tau*xs-s_tau*xc)*(c_tau*xs-s_tau*xc)/
              (c_tau2*ss-cs_tau*cs+s_tau2*cc))))*y_dot;
    state[tid]={xc,xs,cc,ss,cs,tau,c_tau,s_tau,pgram[tid]};
  }
}
