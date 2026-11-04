#include "reference.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

void groupnorm_forward(const float*,const float*,const float*,float*,float*,float*,int,int,int,int);
void groupnorm_backward(const float*,const float*,const float*,const float*,const float*,float*,float*,float*,int,int,int,int);
extern float* groupnorm_variance;
static size_t checks=0,failures=0;
static void ok(bool good,const char* what) {
    ++checks; if(!good && ++failures<=12) std::printf("FAIL %s\n",what);
}
static long double loss(const std::vector<long double>& x,const std::vector<float>& w,
                        const std::vector<float>& bias,const std::vector<float>& dy,
                        int B,int C,int S,int G) {
    int K=C/G,M=K*S;long double total=0;
    for(int q=0;q<B*G;++q) {
        long double m=0,v=0;
        for(int i=0;i<M;++i)m+=x[q*M+i];m/=M;
        for(int i=0;i<M;++i){long double z=x[q*M+i]-m;v+=z*z;}v/=M;
        long double r=1/std::sqrt(v+(long double)float(1e-5));
        for(int i=0;i<M;++i) {
            int c=(q%G)*K+i/S;
            total+=((x[q*M+i]-m)*r*w[c]+bias[c])*dy[q*M+i];
        }
    }
    return total;
}
int main() {
    for(int B:{1,2})for(int C:{1,4,6})for(int S:{1,3,33,257})for(int mode:{0,1,2}) {
        int G=C==6?2:C; if(mode==2)G=1;
        int N=B*C*S,Q=B*G,M=C/G*S;
        std::vector<float>x(N),w(C),bias(C),dy(N),y(N),m(Q),r(Q),v(Q),dx(N),dw(C,0),db(C,0);
        std::vector<float>sy(N),sm(Q),sr(Q),sdx(N),sdw(C,0),sdb(C,0);
        for(int i=0;i<N;++i){x[i]=mode==0?1.f:float((i*17%41)-20)/16;dy[i]=float(i*7%23-11)/8;}
        for(int c=0;c<C;++c){w[c]=mode==1?0.f:float(c-2)/4;bias[c]=float(c+1)/3;}
        groupnorm_variance=v.data();
        groupnorm_forward(x.data(),w.data(),bias.data(),y.data(),m.data(),r.data(),B,C,S,G);
        groupnorm_forward_ref(x.data(),w.data(),bias.data(),sy.data(),sm.data(),sr.data(),B,C,S,G);
        for(int i=0;i<N;++i)ok(!std::memcmp(&y[i],&sy[i],4),"fixture literal forward");
        for(int q=0;q<Q;++q) {
            ok(m[q]==sm[q]&&r[q]==sr[q],"fixture literal statistics");
            long double mu=0,var=0;
            for(int i=0;i<M;++i)mu+=x[q*M+i];mu/=M;
            for(int i=0;i<M;++i){long double z=x[q*M+i]-mu;var+=z*z;}var/=M;
            long double inv=1/std::sqrt(var+(long double)float(1e-5));
            for(int i=0;i<M;++i){int c=(q%G)*(C/G)+i/S;
                long double ideal=((long double)x[q*M+i]-mu)*inv*w[c]+bias[c];
                ok(std::isfinite(y[q*M+i])&&std::fabs(y[q*M+i]-ideal)<=float(1e-2),"fixture independent normalized output");
                if(mode==0)ok(y[q*M+i]==bias[c],"constant input maps to bias");
            }
        }
        for(int call=0;call<3;++call) {
            groupnorm_backward(dy.data(),x.data(),m.data(),r.data(),w.data(),dx.data(),dw.data(),db.data(),B,C,S,G);
            groupnorm_backward_ref(dy.data(),x.data(),sm.data(),sr.data(),w.data(),sdx.data(),sdw.data(),sdb.data(),B,C,S,G);
            for(int i=0;i<N;++i)ok(!std::memcmp(&dx[i],&sdx[i],4)&&std::isfinite(dx[i]),"fixture full source dx");
            for(int c=0;c<C;++c)ok(dw[c]==sdw[c]&&db[c]==sdb[c],"fixture repeated accumulation source order");
        }
        // Independently finite-difference the centered LD scalar loss. Compare
        // every input of small asymmetric networks, not the production function.
        if(mode==2&&N<=72) {
            std::vector<long double> lx(x.begin(),x.end());
            for(int i=0;i<N;++i) {
                long double save=lx[i],h=1e-5L;
                lx[i]=save+h;long double plus=loss(lx,w,bias,dy,B,C,S,G);
                lx[i]=save-h;long double minus=loss(lx,w,bias,dy,B,C,S,G);lx[i]=save;
                ok(std::fabs((plus-minus)/(2*h)-dx[i])<2e-3L,"independent LD loss finite difference dx");
            }
            for(int c=0;c<C;++c) {
                auto wp=w,bp=bias;float h=1.f/1024;
                wp[c]+=h;long double plus=loss(lx,wp,bias,dy,B,C,S,G);
                wp[c]=w[c]-h;long double minus=loss(lx,wp,bias,dy,B,C,S,G);
                ok(std::fabs((plus-minus)/(2*h)-dw[c]/3.L)<2e-3L,"independent affine scale finite difference");
                bp[c]+=h;plus=loss(lx,w,bp,dy,B,C,S,G);
                bp[c]=bias[c]-h;minus=loss(lx,w,bp,dy,B,C,S,G);
                long double actual_step=((long double)(bias[c]+h)-(bias[c]-h));
                ok(std::fabs((plus-minus)/actual_step-db[c]/3.L)<2e-3L,"independent affine bias finite difference");
            }
        }
    }
    // Nonfinite inputs retain source propagation; they are NOT silently fixed.
    for(float special:{std::numeric_limits<float>::infinity(),-std::numeric_limits<float>::infinity(),std::numeric_limits<float>::quiet_NaN()}) {
        float x[3]={1,special,2},w=1,bias=0,y[3],m,r,v,sy[3],sm,sr;
        groupnorm_variance=&v;
        groupnorm_forward(x,&w,&bias,y,&m,&r,1,1,3,1);
        groupnorm_forward_ref(x,&w,&bias,sy,&sm,&sr,1,1,3,1);
        for(int i=0;i<3;++i)ok(std::isnan(y[i])&&std::isnan(sy[i]),"source NaN/Inf propagation retained");
    }
    // Source-quality diagnostic: catastrophic cancellation is not repaired by
    // stable-variance replacement or clamping. This is not a random-input PASS.
    float x[33],w=1,bias=0,y[33],m,r,v;for(int i=0;i<33;++i)x[i]=10000.f+float(i%3)/16;
    groupnorm_variance=&v;groupnorm_forward(x,&w,&bias,y,&m,&r,1,1,33,1);
    std::printf("SOURCE-LIMIT high-DC raw_FP32_variance=%.9g rstd=%.9g (no stable-variance correction)\n",v,r);
    groupnorm_variance=nullptr;
    std::printf("FIXTURES checks=%zu failures=%zu\n",checks,failures);return failures?3:0;
}
