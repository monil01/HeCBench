// Actual production kernels only; check.py supplies independent expected values.
#include "kernels.h"
#include <fstream>
#include <iostream>
#include <string>
static void read(std::ifstream &in,std::vector<float> &a,size_t n) {
    a.resize(n);
    if(!in.read(reinterpret_cast<char*>(a.data()),n*4)) throw std::runtime_error("short fixture");
}
static void write(std::ofstream &out,const std::vector<float> &a) {
    out.write(reinterpret_cast<const char*>(a.data()),a.size()*4);
}
int main(int argc,char **argv) {
    try {
        if(argc==2&&std::string(argv[1])=="mapping") {
            for(int kind=0;kind<2;++kind) for(int i=0;i<15;++i) {
                float center=kind?sq_mid[i]:exp_mid[i];
                for(float x:{std::nextafter(center,-INFINITY),center,std::nextafter(center,INFINITY)})
                    std::cout<<kind<<' '<<i<<' '<<int(quantize(kind?sq_map:exp_map,kind?sq_mid:exp_mid,x))<<'\n';
            }
            return 0;
        }
        if(argc!=5) return 1;
        std::string mode=argv[1];int steps=std::stoi(argv[2]);
        std::ifstream in(argv[3],std::ios::binary);std::ofstream out(argv[4],std::ios::binary);
        uint32_t n,repeat;
        in.read(reinterpret_cast<char*>(&n),4);in.read(reinterpret_cast<char*>(&repeat),4);
        if(!in||steps<=0||n==0||repeat==0) throw std::runtime_error("invalid fixture");
        if(mode=="quantized") {
            Quantized s;read(in,s.p,2*n);read(in,s.g,2*n);read(in,s.ms,2*n);read(in,s.vs,2*n);
            s.m.resize(n);s.v.resize(n);
            in.read(reinterpret_cast<char*>(s.m.data()),n);in.read(reinterpret_cast<char*>(s.v.data()),n);
            if(!in) throw std::runtime_error("short packed fixture");
            for(uint32_t r=0;r<repeat;++r) for(int t=1;t<=steps;++t) quantized_step(s,corrections(t));
            write(out,s.p);write(out,s.ms);write(out,s.vs);
            out.write(reinterpret_cast<const char*>(s.m.data()),n);out.write(reinterpret_cast<const char*>(s.v.data()),n);
        } else {
            Full s;read(in,s.p,n);read(in,s.g,n);read(in,s.m,n);read(in,s.v,n);
            if(mode=="full") full_loop(s,steps,repeat);
            else if(mode=="full-step") for(uint32_t r=0;r<repeat;++r) for(int t=1;t<=steps;++t) full_step(s,corrections(t));
            else throw std::runtime_error("unknown fixture variant");
            write(out,s.p);write(out,s.m);write(out,s.v);
        }
        if(!out) throw std::runtime_error("fixture output failed");
        return 0;
    } catch(const std::exception &e) {std::cerr<<e.what()<<'\n';return 1;}
}
