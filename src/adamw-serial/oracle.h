// Independent expanded-scalar layout, linear quantization, closed-form EMA.
#ifndef ADAMW_SERIAL_ORACLE_H
#define ADAMW_SERIAL_ORACLE_H
#include "kernels.h"
inline int linear_code(float x,bool square) {
    static const float mid[15]={-0.775f,-0.55f,-0.325f,-0.145f,-0.055f,-0.019f,-0.00275f,0.00275f,0.019f,0.055f,0.145f,0.325f,0.55f,0.775f,0.94375f};
    if(std::isnan(x)) throw std::domain_error("undefined reference NaN quantization");
    for(int code=0;code<15;++code) if(x<=(square?float(2*code+3)/32.0f:mid[code])) return code;
    return 15;
}
inline void quantized_oracle(Quantized &s,int t) {
    static const float centers[16]={-0.8875f,-0.6625f,-0.4375f,-0.2125f,-0.0775f,-0.0325f,-0.0055f,0,0.0055f,0.0325f,0.0775f,0.2125f,0.4375f,0.6625f,0.8875f,1};
    const float b1=0.9f,b2=0.999f,rate=0.001f,wd=0.01f,e=1e-8f;
    const float amount=rate/(1.0f-std::pow(b1,float(t))),correction=std::sqrt(1.0f-std::pow(b2,float(t)));
    for(size_t block=0;block<(s.m.size()+63)/64;++block) {
        size_t first=128*block,last=std::min(s.p.size(),first+128);
        float moment[128],variance[128],scale_m=0,scale_v=0;
        for(size_t j=first;j<last;++j) {
            int shift=int(j%2)*4,mcode=(s.m[j/2]>>shift)&15,vcode=(s.v[j/2]>>shift)&15;
            float previous_m=centers[mcode]*s.ms[block],previous_v=(float(vcode+1)/16.0f)*s.vs[block];
            float updated_m=b1*previous_m+(1.0f-b1)*s.g[j],updated_v=b2*previous_v+(1.0f-b2)*(s.g[j]*s.g[j]);
            moment[j-first]=updated_m;variance[j-first]=updated_v;
            s.p[j]=s.p[j]*(1.0f-rate*wd)-amount*(updated_m/(std::sqrt(updated_v)/correction+e));
            if(updated_m>scale_m) scale_m=updated_m;
            if(updated_v>scale_v) scale_v=updated_v;
        }
        s.ms[block]=scale_m;s.vs[block]=scale_v;
        for(size_t j=first;j<last;j+=2) {
            int lm=linear_code(moment[j-first]/scale_m,false),rm=linear_code(moment[j-first+1]/scale_m,false);
            int lv=linear_code(variance[j-first]/scale_v,true),rv=linear_code(variance[j-first+1]/scale_v,true);
            if(rm<0||rm>15||rv<0||rv>15) throw std::runtime_error("invalid oracle code");
            s.m[j/2]=uint8_t(lm);s.v[j/2]=uint8_t(lv);
        }
    }
}
inline Full full_oracle(const Full &initial,int steps,int repeat,bool step_style) {
    Full expected=initial;
    const double b1=double(0.9f),b2=double(0.999f),rate=double(0.001f),wd=double(0.01f),e=double(1e-8f);
    const double multiplier=step_style?double(1.0f-0.001f*0.01f):1-rate*wd;
    std::vector<double> powers1(size_t(steps)*repeat+1),powers2(powers1.size());
    std::vector<double> bias1(size_t(steps)+1),bias2(bias1.size());
    for(size_t u=1;u<powers1.size();++u) {powers1[u]=std::pow(b1,double(u));powers2[u]=std::pow(b2,double(u));}
    for(int t=1;t<=steps;++t) {bias1[t]=1-std::pow(b1,t);bias2[t]=1-std::pow(b2,t);}
    for(size_t i=0;i<initial.p.size();++i) {
        double p=initial.p[i],g=initial.g[i];size_t u=0;
        for(int r=0;r<repeat;++r) for(int t=1;t<=steps;++t) {
            ++u;double m=powers1[u]*initial.m[i]+(1-powers1[u])*g;
            double v=powers2[u]*initial.v[i]+(1-powers2[u])*g*g;
            double root=step_style?std::sqrt(v)/std::sqrt(bias2[t]):std::sqrt(v/bias2[t]);
            p=multiplier*p-rate*(m/bias1[t])/(root+e);
        }
        expected.p[i]=float(p);expected.m[i]=float(powers1[u]*initial.m[i]+(1-powers1[u])*g);
        expected.v[i]=float(powers2[u]*initial.v[i]+(1-powers2[u])*g*g);
    }
    return expected;
}
#endif
