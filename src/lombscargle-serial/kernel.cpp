// Derived from NVIDIA's Apache-2.0 Lombscargle kernel; original license in main.cpp.
#include "lomb.hpp"
#include <math.h>
Work work;
void lombscargle_kernel(int x_shape,int freqs_shape,const float* x,const float* y,
                       const float* freqs,float* pgram,float y_dot,State* states){
  ++work.calls;
  const uint64_t grids=(uint64_t(freqs_shape)+255)/256*256; // Actual CUDA source, NOT ceil(n/256) blocks.
  const uint64_t stride=grids*256;
  for(uint64_t block=0;block<grids;++block){++work.blocks;
    for(unsigned lane=0;lane<256;++lane){++work.lanes;
      const uint64_t tx=block*256+lane;
      for(uint64_t tid=tx;tid<uint64_t(freqs_shape);tid+=stride){++work.active;
        float freq = freqs[tid];
        float xc = 0;
        float xs = 0;
        float cc = 0;
        float ss = 0;
        float cs = 0;
        float c;
        float s;
        for(int j=0;j<x_shape;j++){
          sincosf(freq*x[j],&s,&c);
          xc += y[j]*c;
          xs += y[j]*s;
          cc += c*c;
          ss += s*s;
          cs += c*s;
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
        if(states)states[tid]={xc,xs,cc,ss,cs,tau,c_tau,s_tau,pgram[tid]};
        work.pairs+=x_shape;work.trig+=uint64_t(x_shape)+1;
      }
    }
  }
}
bool native_verify(const float* p,const float* ref,int n){for(int i=0;i<n;++i)if(!isfinite(p[i])||!isfinite(ref[i])||fabsf(p[i]-ref[i])>1e-1f)return false;return true;}
