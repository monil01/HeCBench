// Serial translation of src/ssm-cuda/main.cu and reference.h.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <vector>

#ifndef SSM_BATCH
#define SSM_BATCH 32
#endif
#ifndef SSM_DIM
#define SSM_DIM 2048
#endif
#ifndef SSM_SEQ_LEN
#define SSM_SEQ_LEN 1024
#endif
static constexpr int state_size=8,chunk_size=512;

struct Input {
    int batch,dim,length;
    bool has_z=true,softplus=true;
    std::vector<float> u,delta,a,b,c,d,bias,z;
};
static float softplus(float x) { return x>20.f?x:std::log(1.f+std::exp(x)); }
static float silu(float x) { return x/(1.f+std::exp(-x)); }
static void fill(std::vector<float>& data,float lo,float hi) {
    for (float& value:data) value=lo+(hi-lo)*(float(std::rand())/float(RAND_MAX));
}
static Input initialize(int batch,int dim,int length) {
    Input x;
    x.batch=batch;x.dim=dim;x.length=length;
    const size_t full=size_t(batch)*dim*length;
    x.u.resize(full);x.delta.resize(full);x.a.resize(size_t(dim)*state_size);
    x.b.resize(size_t(batch)*state_size*length);x.c.resize(x.b.size());
    x.d.resize(dim);x.bias.resize(dim);x.z.resize(full);
    std::srand(19937);
    fill(x.u,-1.f,1.f);fill(x.delta,-1.f,1.f);fill(x.a,-1.f,0.f);
    fill(x.b,-1.f,1.f);fill(x.c,-1.f,1.f);fill(x.d,-1.f,1.f);
    fill(x.bias,-1.f,1.f);fill(x.z,-2.f,2.f);
    return x;
}
static float timestep(const Input& x,size_t pos,int d) {
    const float value=x.delta[pos]+x.bias[d];
    return x.softplus?softplus(value):value;
}

// CUDA base mapping: one logical (batch,feature) lane, sequential time.
static void scan_base(const Input& x,std::vector<float>& states,std::vector<float>& out) {
    for (int b=0;b<x.batch;++b)
        for (int d=0;d<x.dim;++d) {
            const size_t row=size_t(b)*x.dim+d,sp=row*state_size,yp=row*x.length;
            float h[state_size];
            for (int n=0;n<state_size;++n) h[n]=states[sp+n];
            for (int l=0;l<x.length;++l) {
                const size_t p=yp+l;
                const float dt=timestep(x,p,d),u=x.u[p];
                float value=x.d[d]*u;
                for (int n=0;n<state_size;++n) {
                    const size_t bc=(size_t(b)*state_size+n)*x.length+l;
                    const float da=std::exp(dt*x.a[size_t(d)*state_size+n]);
                    const float db=dt*x.b[bc];
                    h[n]=da*h[n]+db*u;
                    value+=x.c[bc]*h[n];
                }
                if (x.has_z) value*=silu(x.z[p]);
                out[p]=value;
            }
            for (int n=0;n<state_size;++n) states[sp+n]=h[n];
        }
}

// Independent traversal of source host-reference equations: state-major
// recurrence with output accumulation. No call to either scan implementation.
static void reference(const Input& x,std::vector<float>& states,std::vector<float>& out) {
    std::vector<float> dt(x.length);
    for (int b=0;b<x.batch;++b)
        for (int d=0;d<x.dim;++d) {
            const size_t row=size_t(b)*x.dim+d,yp=row*x.length,sp=row*state_size;
            for (int l=0;l<x.length;++l) {
                dt[l]=timestep(x,yp+l,d);
                out[yp+l]=x.d[d]*x.u[yp+l];
            }
            for (int n=0;n<state_size;++n) {
                float hidden=states[sp+n];
                for (int l=0;l<x.length;++l) {
                    const size_t bc=(size_t(b)*state_size+n)*x.length+l;
                    const float a=std::exp(dt[l]*x.a[size_t(d)*state_size+n]);
                    const float b=dt[l]*x.b[bc];
                    hidden=a*hidden+b*x.u[yp+l];
                    out[yp+l]+=x.c[bc]*hidden;
                }
                states[sp+n]=hidden;
            }
            if (x.has_z) for (int l=0;l<x.length;++l) out[yp+l]*=silu(x.z[yp+l]);
        }
}

// Serial inclusive affine scan: (a,b) means h -> a*h+b, compose later
// pairs with earlier pairs. Carries are consumed in increasing chunk order,
// eliminating the CUDA source's unsynchronized cross-block dependency.
static void scan_chunked(const Input& x,std::vector<float>& states,std::vector<float>& out,
                         std::vector<float>& carry_a,std::vector<float>& carry_b) {
    const int chunks=(x.length+chunk_size-1)/chunk_size;
    float dt[chunk_size];
    for (int b=0;b<x.batch;++b)
        for (int d=0;d<x.dim;++d) {
            const size_t row=size_t(b)*x.dim+d,yp=row*x.length,sp=row*state_size;
            for (int chunk=0;chunk<chunks;++chunk) {
                const int first=chunk*chunk_size,last=std::min(first+chunk_size,x.length);
                for (int l=first;l<last;++l) {
                    dt[l-first]=timestep(x,yp+l,d);
                    out[yp+l]=x.d[d]*x.u[yp+l];
                }
                for (int n=0;n<state_size;++n) {
                    const size_t cp=(row*state_size+n)*chunks+chunk;
                    const float old_a=chunk?carry_a[cp-1]:1.f;
                    const float old_b=chunk?carry_b[cp-1]:states[sp+n];
                    float prefix_a=1.f,prefix_b=0.f,final_a=1.f,final_b=old_b;
                    for (int l=first;l<last;++l) {
                        const size_t bc=(size_t(b)*state_size+n)*x.length+l;
                        const float step=dt[l-first];
                        const float a=std::exp(step*x.a[size_t(d)*state_size+n]);
                        const float drive=(step*x.b[bc])*x.u[yp+l];
                        prefix_a=a*prefix_a;
                        prefix_b=a*prefix_b+drive;
                        final_a=prefix_a*old_a;
                        final_b=prefix_a*old_b+prefix_b;
                        out[yp+l]+=x.c[bc]*final_b;
                    }
                    carry_a[cp]=final_a;carry_b[cp]=final_b;
                    if (chunk==chunks-1) states[sp+n]=final_b;
                }
                if (x.has_z) for (int l=first;l<last;++l) out[yp+l]*=silu(x.z[yp+l]);
            }
        }
}

static float max_error(const std::vector<float>& a,const std::vector<float>& b) {
    float error=0;
    for (size_t i=0;i<a.size();++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return INFINITY;
        error=std::fmax(error,std::fabs(a[i]-b[i]));
    }
    return error;
}
static void print_result(const char* label,float output_error,float state_error) {
    std::printf("  %-22s  err_y=%.3e  err_s=%.3e  %s\n",label,output_error,state_error,
                output_error<1e-3f && state_error<1e-3f?"PASS":"FAIL");
}

int main(int argc,char** argv) {
    if (argc!=2) { std::printf("Usage: %s <repeat>\n",argv[0]);return 1; }
    const int repeat=std::atoi(argv[1]);
    if (repeat<=0) { std::printf("Error: repeat must be positive\n");return 1; }
    try {
        const int batch=SSM_BATCH,dim=SSM_DIM,length=SSM_SEQ_LEN;
        std::printf("  batch=%d  dim=%d  dstate=%d  seqlen=%d  z=yes\n\n",batch,dim,state_size,length);
        std::fflush(stdout);
        const Input x=initialize(batch,dim,length);
        const size_t state_count=size_t(batch)*dim*state_size;
        std::vector<float> expected_state(state_count,0),states(state_count,0);
        std::vector<float> expected(x.u.size()),out(x.u.size());
        reference(x,expected_state,expected);
        scan_base(x,states,out);
        const float base_y=max_error(expected,out),base_s=max_error(expected_state,states);
        std::fill(states.begin(),states.end(),0);
        const size_t carry_count=state_count*((length+chunk_size-1)/chunk_size);
        {
            std::vector<float> ca(carry_count,0),cb(carry_count,0);
            scan_chunked(x,states,out,ca,cb);
        }
        std::printf("  Results vs reference (tolerance=%.0e):\n",1e-3f);
        print_result("Base kernel",base_y,base_s);
        print_result("VLLM-style kernel",max_error(expected,out),max_error(expected_state,states));
        std::fflush(stdout);
        // State persists: first timed base starts with chunked verification's
        // final state; timed chunked starts with last timed base state.
        auto start=std::chrono::steady_clock::now();
        for (int i=0;i<repeat;++i) scan_base(x,states,out);
        auto end=std::chrono::steady_clock::now();
        std::printf("Average execution time of base kernel %f (ms)\n",
                    std::chrono::duration<double,std::milli>(end-start).count()/repeat);
        std::fflush(stdout);
        start=std::chrono::steady_clock::now();
        for (int i=0;i<repeat;++i) {
            // Source allocates/zeros/frees both carries inside each timed
            // vllm-style iteration; retain that timed-region behavior.
            std::vector<float> ca(carry_count,0),cb(carry_count,0);
            scan_chunked(x,states,out,ca,cb);
        }
        end=std::chrono::steady_clock::now();
        std::printf("Average execution time of vllm-style kernel %f (ms)\n",
                    std::chrono::duration<double,std::milli>(end-start).count()/repeat);
    } catch (const std::exception& e) { std::fprintf(stderr,"Error: %s\n",e.what());return 1; }
    return 0; // Source reports accuracy failure on stdout, not exit status.
}
