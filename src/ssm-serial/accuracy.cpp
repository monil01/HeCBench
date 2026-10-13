// Independent causal convolution and analytic state/gradient checks.
#define main benchmark_main
#include "main.cpp"
#undef main

static bool test_input(Input x,bool zero_initial=false) {
    const int length=x.length;
    const bool has_z=x.has_z,plus=x.softplus;
    if (!plus) {
        for (size_t i=0;i<x.delta.size();++i) x.delta[i]=0.125f+float(i%7)*0.03125f;
        std::fill(x.bias.begin(),x.bias.end(),0.0625f);
    }
    std::vector<float> initial(size_t(x.batch)*x.dim*state_size);
    if (!zero_initial)
        for (size_t i=0;i<initial.size();++i) initial[i]=(int(i%9)-4)*0.03125f;
    std::vector<float> base_states=initial,chunk_states=initial,base(x.u.size()),chunk(base.size());
    scan_base(x,base_states,base);
    const size_t count=initial.size()*((length+chunk_size-1)/chunk_size);
    std::vector<float> ca(count,0),cb(count,0);
    scan_chunked(x,chunk_states,chunk,ca,cb);
    double max_y=0,max_s=0;
    for (int b=0;b<x.batch;++b)
        for (int d=0;d<x.dim;++d) {
            const size_t row=size_t(b)*x.dim+d,yp=row*length,sp=row*state_size;
            std::vector<double> expected(length),dt(length),factor(length),drive(length);
            for (int l=0;l<length;++l) {
                const double raw=double(x.delta[yp+l])+x.bias[d];
                dt[l]=plus?(raw>20?raw:std::log(1+std::exp(raw))):raw;
                expected[l]=double(x.d[d])*x.u[yp+l];
            }
            for (int n=0;n<state_size;++n) {
                for (int l=0;l<length;++l) {
                    const size_t bc=(size_t(b)*state_size+n)*length+l;
                    factor[l]=std::exp(dt[l]*x.a[size_t(d)*state_size+n]);
                    drive[l]=dt[l]*x.b[bc]*x.u[yp+l];
                }
                double last=0;
                for (int l=0;l<length;++l) {
                    // Explicit impulse-response expansion, not recurrence:
                    // h_l=h0*product(a_0..a_l)+sum_j drive_j*product(a_{j+1}..a_l).
                    double product=1,hidden=0;
                    for (int j=l;j>=0;--j) { hidden+=drive[j]*product;product*=factor[j]; }
                    hidden+=initial[sp+n]*product;
                    expected[l]+=x.c[(size_t(b)*state_size+n)*length+l]*hidden;
                    last=hidden;
                }
                for (float value:{base_states[sp+n],chunk_states[sp+n]}) {
                    if (!std::isfinite(value)) return false;
                    max_s=std::max(max_s,std::fabs(value-last));
                    if (std::fabs(value-last)>=1e-3) return false;
                }
            }
            for (int l=0;l<length;++l) {
                if (has_z) {
                    const double z=x.z[yp+l];expected[l]*=z/(1+std::exp(-z));
                }
                for (float value:{base[yp+l],chunk[yp+l]}) {
                    if (!std::isfinite(value)) return false;
                    max_y=std::max(max_y,std::fabs(value-expected[l]));
                    if (std::fabs(value-expected[l])>=1e-3) return false;
                }
            }
        }
    // Validate affine initial-state sensitivity analytically on a repeated
    // call. Repetition must carry final hidden state, not reset to zero.
    auto old=base_states;
    scan_base(x,base_states,base);
    scan_chunked(x,chunk_states,chunk,ca,cb);
    for (int b=0;b<x.batch;++b)
        for (int d=0;d<x.dim;++d)
            for (int n=0;n<state_size;++n) {
                const size_t row=size_t(b)*x.dim+d,sp=row*state_size+n;
                double decay=1;
                for (int l=0;l<length;++l) {
                    const double raw=double(x.delta[row*length+l])+x.bias[d];
                    const double dt=plus?(raw>20?raw:std::log(1+std::exp(raw))):raw;
                    decay*=std::exp(dt*x.a[size_t(d)*state_size+n]);
                }
                const double expected=old[sp]+decay*(old[sp]-initial[sp]);
                if (std::fabs(base_states[sp]-expected)>=1e-3 ||
                    std::fabs(chunk_states[sp]-expected)>=1e-3) return false;
            }
    std::printf("PASS convolution/initial-state-affinity length=%d z=%d softplus=%d max_y=%g max_state=%g\n",
                length,has_z,plus,max_y,max_s);
    return true;
}

static bool test(int length,bool has_z,bool plus) {
    Input x=initialize(2,3,length);
    x.has_z=has_z;x.softplus=plus;
    return test_input(x);
}

// Capture four independent rows from the EXACT full standard seeded stream,
// consuming even all discarded rand calls in original array-fill order.
// This is sampled accuracy evidence, not a reduced standard timed run.
static bool standard_samples() {
    Input x;
    x.batch=2;x.dim=2;x.length=1024;
    x.u.resize(4*1024);x.delta.resize(x.u.size());x.z.resize(x.u.size());
    x.a.resize(2*state_size);x.b.resize(2*state_size*1024);x.c.resize(x.b.size());
    x.d.resize(2);x.bias.resize(2);
    std::srand(19937);
    for (int array=0;array<2;++array)
        for (int b=0;b<32;++b)
            for (int d=0;d<2048;++d)
                for (int l=0;l<1024;++l) {
                    const float v=-1.f+2.f*(float(std::rand())/float(RAND_MAX));
                    if ((b==0 || b==31) && (d==0 || d==2047)) {
                        const size_t p=(size_t(b==31)*2+(d==2047))*1024+l;
                        (array==0?x.u:x.delta)[p]=v;
                    }
                }
    for (int d=0;d<2048;++d)
        for (int n=0;n<state_size;++n) {
            const float v=-1.f+float(std::rand())/float(RAND_MAX);
            if (d==0 || d==2047) x.a[size_t(d==2047)*state_size+n]=v;
        }
    for (int array=0;array<2;++array)
        for (int b=0;b<32;++b)
            for (int n=0;n<state_size;++n)
                for (int l=0;l<1024;++l) {
                    const float v=-1.f+2.f*(float(std::rand())/float(RAND_MAX));
                    if (b==0 || b==31) (array==0?x.b:x.c)[(size_t(b==31)*state_size+n)*1024+l]=v;
                }
    for (int array=0;array<2;++array)
        for (int d=0;d<2048;++d) {
            const float v=-1.f+2.f*(float(std::rand())/float(RAND_MAX));
            if (d==0 || d==2047) (array==0?x.d:x.bias)[d==2047]=v;
        }
    for (int b=0;b<32;++b)
        for (int d=0;d<2048;++d)
            for (int l=0;l<1024;++l) {
                const float v=-2.f+4.f*(float(std::rand())/float(RAND_MAX));
                if ((b==0 || b==31) && (d==0 || d==2047))
                    x.z[(size_t(b==31)*2+(d==2047))*1024+l]=v;
            }
    const bool ok=test_input(x,true);
    if (ok) std::printf("PASS exact standard RNG-stream samples: batches0/31 features0/2047 length1024\n");
    return ok;
}

static bool constant_test() {
    Input x=initialize(1,1,1025);
    x.has_z=false;x.softplus=false;
    std::fill(x.u.begin(),x.u.end(),1.f);std::fill(x.delta.begin(),x.delta.end(),0.5f);
    std::fill(x.a.begin(),x.a.end(),0.f);std::fill(x.b.begin(),x.b.end(),0.25f);
    std::fill(x.c.begin(),x.c.end(),0.5f);x.d[0]=0.25f;x.bias[0]=0;
    std::vector<float> state(state_size,0.125f),out(1025);
    std::vector<float> ca(state_size*3),cb(ca.size());
    scan_chunked(x,state,out,ca,cb);
    for (int l=0;l<1025;++l) {
        const double expected=0.25+4*(0.125+0.125*(l+1));
        if (out[l]!=expected) return false;
    }
    for (float h:state) if (h!=128.25f) return false;
    if (softplus(21.f)!=21.f || silu(0.f)!=0.f) return false;
    std::printf("PASS exact A=0 linear-state analytic case across three chunks and softplus cutoff\n");
    return true;
}

int main(int argc,char**) {
    for (int len:{1,4,511,512,513,1025})
        for (bool z:{false,true})
            for (bool plus:{false,true}) if (!test(len,z,plus)) return 1;
    if (!constant_test()) return 1;
    if (argc>1 && !standard_samples()) return 1;
    std::printf("PASS independent SSM accuracy (outputs, final states, carries, repeated-state evolution)\n");
}
