// Serial reference of cuMF_SGD's HeCBench CUDA source. See README.md for
// serialization of undefined GPU races and the original k=80 default bug.
#include "half.h"
#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
static void elapsed(Clock::time_point start) {
    printf("time elapsed:%.8fs\n\n\n", std::chrono::duration<double>(Clock::now()-start).count());
}
struct Parameter {
    int k=80, num_workers=12, u_grid=1, v_grid=1, x_grid=1, y_grid=1;
    int ux=1, vy=1, num_iters=30, gpu=0;
    float lambda_p=.05f, lambda_q=.05f, lrate=0, alpha=.01f, beta=.01f;
};
struct Argument {
    Parameter param;
    std::string tr_path, va_path, model_path;
    void print() const {
        const auto &p=param;
        printf("k          :%d\nnum_workers:%d\nu_grid     :%d\nv_grid     :%d\nx_grid     :%d\ny_grid     :%d\nux         :%d\nvy         :%d\nnum_iters  :%d\ngpu        :%d\n",p.k,p.num_workers,p.u_grid,p.v_grid,p.x_grid,p.y_grid,p.ux,p.vy,p.num_iters,p.gpu);
        printf("lambda_p   :%.5f\nlambda_q   :%.5f\nlrate      :%.5f\nalpha      :%.4f\nbeta       :%.4f\ntr_path    :%s\nva_path    :%s\nmodel_path :%s\n",p.lambda_p,p.lambda_q,p.lrate,p.alpha,p.beta,tr_path.c_str(),va_path.c_str(),model_path.c_str());
    }
};
static int integer(const std::string &s) {
    size_t end=0; long long n=std::stoll(s,&end);
    if(end!=s.size() || n<INT_MIN || n>INT_MAX) throw std::invalid_argument("invalid integer");
    return int(n);
}
static float real(const std::string &s) {
    size_t end=0; float x=std::stof(s,&end);
    if(end!=s.size() || !std::isfinite(x)) throw std::invalid_argument("invalid number");
    return x;
}
static Argument parse(int argc, char **argv) {
    Argument a; auto &p=a.param; int i=1;
    while(i<argc && argv[i][0]=='-') {
        std::string key=argv[i++];
        if(i==argc) throw std::invalid_argument("option needs a value: "+key);
        std::string s=argv[i++];
        if(key=="-p") a.va_path=s;
        else if(key=="-l") {
            auto comma=s.find(','); p.lambda_p=real(s.substr(0,comma));
            p.lambda_q=comma==std::string::npos ? p.lambda_p : real(s.substr(comma+1));
        } else if(key=="-a") p.alpha=real(s);
        else if(key=="-b") p.beta=real(s);
        else if(key=="-r") p.lrate=real(s);
        else if(key=="-k") p.k=integer(s);
        else if(key=="-t") p.num_iters=integer(s);
        else if(key=="-g") p.gpu=integer(s);
        else if(key=="-s") {
            int n=integer(s);
            if(n<=0 || n>INT_MAX-3) throw std::invalid_argument("invalid worker count");
            p.num_workers=((n+3)/4)*4;
        } else if(key=="-u") p.u_grid=integer(s);
        else if(key=="-v") p.v_grid=integer(s);
        else if(key=="-x") p.x_grid=integer(s);
        else if(key=="-y") p.y_grid=integer(s);
        else throw std::invalid_argument("unknown option: "+key);
    }
    if(i==argc) throw std::invalid_argument("training data not specified");
    a.tr_path=argv[i++];
    a.model_path=i<argc ? argv[i++] : a.tr_path.substr(a.tr_path.find_last_of('/')+1)+".model";
    if(i!=argc) throw std::invalid_argument("invalid argument");
    if(p.k<=0 || p.num_iters<=0 || p.u_grid<=0 || p.v_grid<=0 || p.x_grid<=0 || p.y_grid<=0)
        throw std::invalid_argument("dimensions, iterations and grids must be positive");
    if(p.u_grid==1 && p.v_grid==1) p.x_grid=p.y_grid=1;
    long long ux=1LL*p.u_grid*p.x_grid, vy=1LL*p.v_grid*p.y_grid;
    if(ux>INT_MAX || vy>INT_MAX || ux*vy>INT_MAX) throw std::invalid_argument("grid too large");
    p.ux=int(ux); p.vy=int(vy);
    return a;
}
struct Node {int u,v; float rate;};
static_assert(sizeof(Node)==12,"binary rating record must have 12 bytes");
struct Problem {int m=1,n=1; size_t u_seg=0,v_seg=0; std::vector<Node> r; std::vector<size_t> offset;};
struct Model {int m,n,k; float b; std::vector<uint16_t> p,q; std::vector<float> fp,fq;};
static Problem read_problem(const std::string &path) {
    printf("read problem called\n"); auto start=Clock::now(); Problem prob;
    std::vector<std::string> files;
    for(int i=0;i<80;++i) {
        std::string f=path+std::to_string(i);
        if(std::ifstream(f,std::ios::binary).good()) files.push_back(f);
    }
    bool single=files.empty(); if(single) files.push_back(path);
    for(const auto &f:files) {
        std::ifstream in(f,std::ios::binary|std::ios::ate);
        if(!in) throw std::runtime_error("file "+f+" open failed");
        auto bytes=in.tellg();
        if(bytes<=0 || bytes%12) throw std::runtime_error("invalid binary rating file size: "+f);
        size_t count=size_t(bytes)/12, old=prob.r.size();
        if(count>prob.r.max_size()-old) throw std::runtime_error("rating file too large");
        prob.r.resize(old+count); in.seekg(0);
        if(!in.read(reinterpret_cast<char*>(prob.r.data()+old),bytes)) throw std::runtime_error("short read: "+f);
        for(size_t j=old;j<prob.r.size();++j) {
            const auto &r=prob.r[j];
            if(r.u<0 || r.v<0 || r.u==INT_MAX || r.v==INT_MAX || !std::isfinite(r.rate))
                throw std::runtime_error("invalid rating record");
            prob.m=std::max(prob.m,r.u+1); prob.n=std::max(prob.n,r.v+1);
        }
    }
    if(single) printf("prob.nnz = %zu\n",prob.r.size());
    printf("m:%d, n:%d, nnz:%zu\n",prob.m,prob.n,prob.r.size()); elapsed(start); return prob;
}
static std::vector<int> random_map(int n) {
    std::vector<int> map(n); std::iota(map.begin(),map.end(),0);
    std::mt19937 g(123); std::shuffle(map.begin(),map.end(),g); return map;
}
static void grid_problem(Problem &tr,const Parameter &p) {
    printf("grid problem ...\n"); auto start=Clock::now();
    tr.u_seg=(size_t(tr.m)+p.ux-1)/p.ux; tr.v_seg=(size_t(tr.n)+p.vy-1)/p.vy;
    size_t grids=size_t(p.ux)*p.vy;
    std::vector<size_t> counts(grids,0);
    auto id=[&](const Node &r){return (size_t(r.u)/tr.u_seg)*p.vy+size_t(r.v)/tr.v_seg;};
    for(const auto &r:tr.r) ++counts[id(r)];
    tr.offset.resize(grids+1); tr.offset[0]=0;
    for(size_t j=0;j<grids;++j) tr.offset[j+1]=tr.offset[j]+counts[j];
    auto pivot=tr.offset;
    // Same in-place partition order as grid_problem in the CUDA source.
    for(size_t j=0;j<grids;++j) {
        while(pivot[j]<tr.offset[j+1]) {
            size_t dest=id(tr.r[pivot[j]]);
            if(dest==j) ++pivot[j];
            else { std::swap(tr.r[pivot[j]],tr.r[pivot[dest]]); ++pivot[dest]; }
        }
    }
    elapsed(start);
}
static uint32_t lcg(uint32_t &s) { s=(26757677u*s+1u)&0x7fffffffu; return s; }
static float random_float(uint32_t &s) {return float(lcg(s))/2147483648.0f;}
static std::vector<uint16_t> init_feature(int grid,size_t seg,int k) {
    float scale=float(std::sqrt(1.0/k)); size_t size=seg*size_t(k);
    size_t state_size=(seg/256+1)*256;
    printf("state_size (a multiple of 256):%zu\n\tnumber of thread blocks:%zu\n\tarraysize:%zu\n",state_size,(size+255)/256,size);
    std::vector<uint32_t> state(state_size);
    for(size_t i=0;i<state_size;++i) {state[i]=5551212u^uint32_t(i); lcg(state[i]);}
    std::vector<uint16_t> result(size*grid);
    for(int g=0;g<grid;++g) {
        printf("grid:%d\n",g);
        // GPU initializer aliases states across threads; increasing index is
        // the documented serial ordering of those accesses.
        for(size_t i=0;i<size;++i) result[size*g+i]=to_half(random_float(state[i%state_size])*scale);
    }
    return result;
}
static void update_rating(const Node &r,uint16_t *p,uint16_t *q,int k,float rate,float lp,float lq) {
    // Match the warp's four products per lane and shuffle-down tree for k128.
    float lane[32]={};
    for(int l=0;l<32;++l) {
        for(int d=l;d<k;d+=32) {
            float pv=from_half(p[d]),qv=from_half(q[d]);
            lane[l]=d==l ? pv*qv : std::fma(pv,qv,lane[l]);
        }
    }
    for(int step=16;step;step/=2) for(int l=0;l<step;++l) lane[l]+=lane[l+step];
    float error=r.rate-lane[0];
    for(int d=0;d<k;++d) {
        float pv=from_half(p[d]),qv=from_half(q[d]);
        // nvcc's default contraction yields these fused FP32 operations.
        float gp=std::fma(error,qv,-lp*pv),gq=std::fma(error,pv,-lq*qv);
        p[d]=to_half(std::fma(rate,gp,pv)); q[d]=to_half(std::fma(rate,gq,qv));
    }
}
static void update(Problem &tr,Model &model,const Parameter &p) {
    printf("sgd_update_k128 ...\n"); auto start=Clock::now();
    std::vector<uint32_t> state(p.num_workers);
    for(int i=0;i<p.num_workers;++i) {state[i]=5551212u^uint32_t(i); lcg(state[i]);}
    std::vector<float> dynamic_rate(p.num_iters);
    for(int i=0;i<p.num_iters;++i) dynamic_rate[i]=float(p.alpha/(1+p.beta*std::pow(i,1.5))+p.lrate);
    auto run_grid=[&](int gx,int gy,int iter) {
        size_t id=size_t(gx)*p.vy+gy, count=tr.offset[id+1]-tr.offset[id];
        if(!count) return;
        size_t updates=(count+size_t(p.num_workers)*128-1)/(size_t(p.num_workers)*128);
        uint16_t *pv=model.p.data()+size_t(gx)*tr.u_seg*p.k;
        uint16_t *qv=model.q.data()+size_t(gy)*tr.v_seg*p.k;
        for(size_t batch=0;batch<updates;++batch) for(int worker=0;worker<p.num_workers;++worker) {
            // The GPU expression promotes nnz to float before multiplication.
            size_t origin=size_t(random_float(state[worker])*float(count))%count;
            for(int j=0;j<128;++j) {
                const Node &r=tr.r[tr.offset[id]+(origin+j)%count];
                update_rating(r,pv+size_t(r.u)*p.k,qv+size_t(r.v)*p.k,p.k,dynamic_rate[iter],p.lambda_p,p.lambda_q);
            }
        }
    };
    std::mt19937 g(123);
    std::vector<int> us(p.u_grid),vs(p.v_grid),xs(p.x_grid),ys(p.y_grid);
    std::vector<int> uvs(p.u_grid*p.v_grid),xys(p.x_grid*p.y_grid);
    std::iota(us.begin(),us.end(),0); std::iota(vs.begin(),vs.end(),0);
    std::iota(xs.begin(),xs.end(),0); std::iota(ys.begin(),ys.end(),0);
    std::iota(uvs.begin(),uvs.end(),0); std::iota(xys.begin(),xys.end(),0);
    for(int iter=0;iter<p.num_iters;++iter) {
        if(p.u_grid==1 && p.v_grid==1) run_grid(0,0,iter);
        else if(p.x_grid==1 && p.y_grid==1) {
            std::shuffle(us.begin(),us.end(),g);
            for(int u:us) {std::shuffle(vs.begin(),vs.end(),g); for(int v:vs) run_grid(u,v,iter);}
        } else {
            std::shuffle(uvs.begin(),uvs.end(),g); std::shuffle(us.begin(),us.end(),g);
            // Source fills global_*_list indexed by local_id, so the shuffled
            // subgrid enumeration is ultimately visited in local_id order.
            for(int ui=0;ui<p.u_grid;++ui) for(int vi=0;vi<p.v_grid;++vi) {
                int uv=uvs[ui*p.v_grid+vi];
                std::shuffle(xs.begin(),xs.end(),g); std::shuffle(xys.begin(),xys.end(),g);
                for(int x=0;x<p.x_grid;++x) std::shuffle(ys.begin(),ys.end(),g);
                for(int x=0;x<p.x_grid;++x) for(int y=0;y<p.y_grid;++y)
                    run_grid((uv/p.v_grid)*p.x_grid+x,(uv%p.v_grid)*p.y_grid+y,iter);
            }
        }
    }
    model.fp.resize(model.p.size()); model.fq.resize(model.q.size());
    for(size_t i=0;i<model.p.size();++i) model.fp[i]=from_half(model.p[i]);
    for(size_t i=0;i<model.q.size();++i) model.fq[i]=from_half(model.q[i]);
    elapsed(start);
}
static Model train(Problem &tr,Parameter p) {
    printf("sgd_train called\n");
    double ex=0,ex2=0; for(const auto &r:tr.r) {ex+=r.rate; ex2+=double(r.rate)*r.rate;}
    ex/=tr.r.size(); ex2/=tr.r.size();
    float ave=float(ex),dev=float(std::sqrt(std::max(0.0,ex2-ex*ex))),scale=std::max(1e-4f,dev);
    auto pm=random_map(tr.m),qm=random_map(tr.n);
    for(auto &r:tr.r) {r.u=pm[r.u]; r.v=qm[r.v];}
    grid_problem(tr,p);
    float inv= float(1.0/scale);
    for(auto &r:tr.r) {r.rate*=inv; r.u%=tr.u_seg; r.v%=tr.v_seg;}
    p.lambda_p/=scale; p.lambda_q/=scale;
    printf("init model ...\n"); auto start=Clock::now();
    Model model; model.m=tr.m; model.n=tr.n; model.k=p.k; model.b=ave/dev;
    model.p=init_feature(p.ux,tr.u_seg,p.k); model.q=init_feature(p.vy,tr.v_seg,p.k); elapsed(start);
    update(tr,model,p);
    printf("scale model ...\n"); start=Clock::now(); float factor=std::sqrt(scale);
    for(size_t i=0;i<size_t(model.m)*p.k;++i) model.fp[i]*=factor;
    for(size_t i=0;i<size_t(model.n)*p.k;++i) model.fq[i]*=factor;
    elapsed(start);
    printf("shuffle model ...\n"); start=Clock::now();
    auto restore=[&](std::vector<float> &v,const std::vector<int> &map) {
        std::vector<float> original(size_t(map.size())*p.k);
        for(size_t i=0;i<map.size();++i) for(int d=0;d<p.k;++d) original[i*p.k+d]=v[size_t(map[i])*p.k+d];
        v.swap(original);
    };
    restore(model.fp,pm); restore(model.fq,qm); elapsed(start); return model;
}
static void save_model(const Model &m,const std::string &path) {
    printf("save_model ...\n"); std::ofstream out(path,std::ios::binary|std::ios::trunc);
    if(!out) throw std::runtime_error("save model failed");
    int header[4]={0,m.m,m.n,m.k}; out.write(reinterpret_cast<const char*>(header),sizeof header);
    out.write(reinterpret_cast<const char*>(&m.b),sizeof m.b);
    printf("saving feature p(%d)...\n",m.m);
    out.write(reinterpret_cast<const char*>(m.fp.data()),std::streamsize(m.fp.size()*sizeof(float)));
    printf("saving feature q(%d)...\n",m.n);
    out.write(reinterpret_cast<const char*>(m.fq.data()),std::streamsize(m.fq.size()*sizeof(float)));
    if(!out) throw std::runtime_error("save model failed");
}
int main(int argc,char **argv) {
    try {
        auto arg=parse(argc,argv); arg.print(); fflush(stdout);
        auto tr=read_problem(arg.tr_path); auto model=train(tr,arg.param); save_model(model,arg.model_path);
        printf("\ntraining application finished...\n\n\n"); return 0;
    } catch(const std::exception &e) {fprintf(stderr,"%s\n",e.what()); return 1;}
}
