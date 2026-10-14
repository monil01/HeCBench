// Serial translation of adamw-omp/kernels.h (MIT, Less Wright 2023).
#ifndef ADAMW_SERIAL_KERNELS_H
#define ADAMW_SERIAL_KERNELS_H
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>
constexpr int block_size=64;
constexpr float beta1=0.9f,beta2=0.999f,lr=1e-3f,decay=1e-2f,eps=1e-8f;
constexpr float residual1=1.0f-beta1,residual2=1.0f-beta2,decay_update=1.0f-lr*decay;
static const float exp_map[16]={-0.8875f,-0.6625f,-0.4375f,-0.2125f,-0.0775f,-0.0325f,-0.0055f,0,0.0055f,0.0325f,0.0775f,0.2125f,0.4375f,0.6625f,0.8875f,1};
static const float exp_mid[15]={-0.775f,-0.55f,-0.325f,-0.145f,-0.055f,-0.019f,-0.00275f,0.00275f,0.019f,0.055f,0.145f,0.325f,0.55f,0.775f,0.94375f};
static const float sq_map[16]={0.0625f,0.125f,0.1875f,0.25f,0.3125f,0.375f,0.4375f,0.5f,0.5625f,0.625f,0.6875f,0.75f,0.8125f,0.875f,0.9375f,1};
static const float sq_mid[15]={0.09375f,0.15625f,0.21875f,0.28125f,0.34375f,0.40625f,0.46875f,0.53125f,0.59375f,0.65625f,0.71875f,0.78125f,0.84375f,0.90625f,0.96875f};
struct Quantized {std::vector<float> p,g,ms,vs;std::vector<uint8_t> m,v;};
struct Full {std::vector<float> p,g,m,v;};
struct Corrections {float first,second,second_sqrt,step_size;};
inline Corrections corrections(int t) {
    float a=1.0f-std::pow(beta1,float(t)),b=1.0f-std::pow(beta2,float(t));
    return {a,b,std::sqrt(b),lr/a};
}
inline uint8_t quantize(const float *map,const float *mid,float x) {
    if(std::isnan(x)) throw std::domain_error("undefined source NaN quantization");
    int low=0,high=15;
    if(x<=map[0]) return 0;
    if(map[15]<=x) return 15;
    while(low<high) {int center=(low+high)>>1;if(map[center]<=x) low=center+1;else high=center;}
    return uint8_t(mid[low-1]<x?low:low-1);
}
inline void quantized_step(Quantized &s,Corrections c) {
    for(size_t base=0,block=0;base<s.m.size();base+=64,++block) {
        float ml[64],mr[64],vl[64],vr[64],maximum_m=0,maximum_v=0;
        size_t used=std::min(size_t(64),s.m.size()-base);
        const float old_ms=s.ms[block],old_vs=s.vs[block];
        for(size_t lane=0;lane<used;++lane) {
            size_t i=base+lane,j=2*i;
            ml[lane]=exp_map[s.m[i]&15]*old_ms;mr[lane]=exp_map[(s.m[i]>>4)&15]*old_ms;
            vl[lane]=sq_map[s.v[i]&15]*old_vs;vr[lane]=sq_map[(s.v[i]>>4)&15]*old_vs;
            ml[lane]=beta1*ml[lane]+residual1*s.g[j];mr[lane]=beta1*mr[lane]+residual1*s.g[j+1];
            vl[lane]=beta2*vl[lane]+residual2*(s.g[j]*s.g[j]);
            vr[lane]=beta2*vr[lane]+residual2*(s.g[j+1]*s.g[j+1]);
            s.p[j]=s.p[j]*decay_update-c.step_size*(ml[lane]/(std::sqrt(vl[lane])/c.second_sqrt+eps));
            s.p[j+1]=s.p[j+1]*decay_update-c.step_size*(mr[lane]/(std::sqrt(vr[lane])/c.second_sqrt+eps));
            // Original signed maximum, not maximum absolute magnitude.
            maximum_m=std::fmax(maximum_m,std::fmax(ml[lane],mr[lane]));
            maximum_v=std::fmax(maximum_v,std::fmax(vl[lane],vr[lane]));
        }
        s.ms[block]=maximum_m;s.vs[block]=maximum_v;
        for(size_t lane=0;lane<used;++lane) {
            uint8_t a=quantize(exp_map,exp_mid,ml[lane]/maximum_m),b=quantize(exp_map,exp_mid,mr[lane]/maximum_m);
            uint8_t u=quantize(sq_map,sq_mid,vl[lane]/maximum_v),v=quantize(sq_map,sq_mid,vr[lane]/maximum_v);
            // Source mask deliberately lacks <<4: the high nibble clears.
            s.m[base+lane]=uint8_t((a&15)|(b&240));s.v[base+lane]=uint8_t((u&15)|(v&240));
        }
    }
}
inline void full_step(Full &s,Corrections c) {
    for(size_t i=0;i<s.p.size();++i) {
        s.m[i]=beta1*s.m[i]+residual1*s.g[i];s.v[i]=beta2*s.v[i]+residual2*(s.g[i]*s.g[i]);
        s.p[i]=s.p[i]*decay_update-c.step_size*(s.m[i]/(std::sqrt(s.v[i])/c.second_sqrt+eps));
    }
}
inline void full_loop(Full &s,int steps,int repeat) {
    std::vector<Corrections> c(size_t(steps)+1);
    for(int t=1;t<=steps;++t) c[t]=corrections(t);
    for(int r=0;r<repeat;++r) for(size_t i=0;i<s.p.size();++i) {
        const float gradient=s.g[i]/1.0f;
        float p=s.p[i],m=s.m[i],v=s.v[i];
        for(int t=1;t<=steps;++t) {
            m=beta1*m+residual1*gradient;v=beta2*v+residual2*gradient*gradient;
            float m_hat=m/c[t].first,v_hat=v/c[t].second;
            p=p-lr*(m_hat/(std::sqrt(v_hat)+eps)+decay*p);
        }
        s.p[i]=p;s.m[i]=m;s.v[i]=v;
    }
}
#endif
