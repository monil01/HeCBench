#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <string>
#include "kernels.h"
#include "oracle.h"
static size_t positive(const char *arg) {
    std::string s(arg);size_t end=0;unsigned long long value=std::stoull(s,&end);
    if(s.empty()||s[0]=='-'||end!=s.size()||value==0||value>=size_t(std::numeric_limits<int>::max()))
        throw std::invalid_argument("expected positive integer fitting source dimensions");
    return size_t(value);
}
static float compare(const std::vector<float> &a,const std::vector<float> &b) {
    if(a.size()!=b.size()) throw std::runtime_error("output size mismatch");
    float maximum=0;
    for(size_t i=0;i<a.size();++i) {
        if(!std::isfinite(a[i])||!std::isfinite(b[i])) throw std::runtime_error("nonfinite result/reference");
        maximum=std::fmax(maximum,std::fabs(a[i]-b[i]));
    }
    return maximum;
}
static Quantized initialize(size_t n) {
    Quantized s;s.p.resize(2*n);s.g.resize(2*n);s.ms.resize(2*n);s.vs.resize(2*n);s.m.resize(n);s.v.resize(n);
    std::mt19937 gen(19937);std::uniform_real_distribution<float> dist(0,1);
    for(size_t j=0;j<2*n;++j) {s.ms[j]=dist(gen);s.vs[j]=dist(gen);s.g[j]=dist(gen);s.p[j]=dist(gen);}
    for(size_t j=0;j<n;++j) {s.m[j]=uint8_t(int(256*dist(gen)));s.v[j]=uint8_t(int(256*dist(gen)));}
    return s;
}
int main(int argc,char **argv) {
    try {
        std::string variant="quantized";int first=1;
        if(argc>2&&std::string(argv[1])=="--variant") {variant=argv[2];first=3;}
        int args=argc-first;
        if(args<2||args>3) {
            std::printf("Usage: %s [--variant quantized|full|full-julia|full-step] <vector size> <number of time steps> [repeat]\n",argv[0]);return 1;
        }
        if(first==1&&args==3) variant="full";
        size_t n=positive(argv[first]);int steps=int(positive(argv[first+1]));bool loop=variant=="full"||variant=="full-julia";
        if(variant!="quantized"&&variant!="full-step"&&!loop) throw std::invalid_argument("unknown variant");
        if(args==3&&!loop) throw std::invalid_argument("repeat is only defined for full-loop variants");
        int repeat=loop?(args==3?int(positive(argv[first+2])):5):1;
        if(n>size_t(std::numeric_limits<int>::max())/2||size_t(steps)*size_t(repeat)>size_t(std::numeric_limits<int>::max()))
            throw std::invalid_argument("source dimension/time overflow");
        using Clock=std::chrono::steady_clock;float error=0;double ms=0;bool passed=true;
        if(variant=="quantized") {
            Quantized state=initialize(n),expected=state;
            for(int t=1;t<=steps;++t) {quantized_step(state,corrections(t));quantized_oracle(expected,t);}
            error=std::max(compare(state.p,expected.p),std::max(compare(state.ms,expected.ms),compare(state.vs,expected.vs)));
            passed=state.m==expected.m&&state.v==expected.v&&error<=1e-3f;
            std::printf("Absolute maximum error: %f\n%s\n",error,passed?"PASS":"FAIL");
            auto start=Clock::now();for(int t=1;t<=steps;++t) quantized_step(state,corrections(t));
            ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count()/steps;
            for(int t=1;t<=steps;++t) quantized_oracle(expected,t);
            float after=std::max(compare(state.p,expected.p),std::max(compare(state.ms,expected.ms),compare(state.vs,expected.vs)));
            passed=passed&&after<=1e-3f&&state.m==expected.m&&state.v==expected.v;
        } else {
            Full state;
            if(loop) {
                state.p.assign(n,0.5f);state.g.resize(n);state.m.assign(n,0);state.v.assign(n,0);
                for(size_t i=0;i<n;++i) state.g[i]=float((i+(variant=="full-julia"))%7)*0.01f;
            } else {Quantized random=initialize(n);state.p=random.p;state.g=random.g;state.m.assign(2*n,0);state.v.assign(2*n,0);}
            Full initial=state;
            if(!loop) {
                Full expected=full_oracle(initial,steps,1,true);
                for(int t=1;t<=steps;++t) full_step(state,corrections(t));
                error=std::max(compare(state.p,expected.p),std::max(compare(state.m,expected.m),compare(state.v,expected.v)));
                passed=error<=1e-3f;std::printf("Absolute maximum error: %f\n%s\n",error,passed?"PASS":"FAIL");
            }
            auto start=Clock::now();if(loop) full_loop(state,steps,repeat);else for(int t=1;t<=steps;++t) full_step(state,corrections(t));
            ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count()/(loop?repeat:steps);
            Full expected;
            if(loop) {
                // Fixture has exactly seven initial-state/gradient classes.
                Full classes;size_t count=std::min(n,size_t(7));
                classes.p.assign(initial.p.begin(),initial.p.begin()+count);classes.g.assign(initial.g.begin(),initial.g.begin()+count);
                classes.m.assign(count,0);classes.v.assign(count,0);
                Full answers=full_oracle(classes,steps,repeat,false);expected=initial;
                for(size_t i=0;i<n;++i) {expected.p[i]=answers.p[i%7];expected.m[i]=answers.m[i%7];expected.v[i]=answers.v[i%7];}
            } else expected=full_oracle(initial,steps,2,true);
            float after=std::max(compare(state.p,expected.p),std::max(compare(state.m,expected.m),compare(state.v,expected.v)));
            if(loop) {error=after;passed=error<1e-3f;std::printf("Absolute maximum error: %f\n%s\n",error,passed?"PASS":"FAIL");}
            else passed=passed&&after<=1e-3f;
        }
        std::printf("Average kernel execution time %f (ms)\n",ms);
        if(!passed) {std::puts("FAIL");std::fprintf(stderr,"independent state validation failed\n");return 1;}return 0;
    } catch(const std::exception &e) {std::fprintf(stderr,"%s\n",e.what());return 1;}
}
