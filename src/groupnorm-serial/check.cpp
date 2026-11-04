// Whole observed artifact validator: literal source CPU AND independent LD math.
// No production functions are linked into this program.
#include "reference.h"
#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

static unsigned long long checks=0, failures=0;
static void require(bool yes,const char* what) {
    ++checks;
    if (!yes && ++failures <= 12) std::fprintf(stderr,"FAIL %s\n",what);
}
static std::vector<float> read(const std::string& dir,const char* name,size_t n) {
    std::ifstream f(dir+"/"+name+".f32",std::ios::binary);
    std::vector<float> a(n);
    if (!f.read(reinterpret_cast<char*>(a.data()),n*sizeof(float)) || f.peek()!=EOF)
        throw std::runtime_error("invalid whole field "+std::string(name));
    return a;
}
static void exact(const std::vector<float>& a,const std::vector<float>& b,const char* what) {
    require(a.size()==b.size(),what);
    for (size_t i=0;i<a.size();++i) {
        require(std::isfinite(a[i]) && std::isfinite(b[i]),"finite source/actual");
        require(std::memcmp(&a[i],&b[i],sizeof(float))==0,what);
    }
}

// Independent glibc TYPE_3 additive recurrence: degree 31, lag 3,
// Park-Miller seed expansion and 310 discarded outputs. srand(0) means seed 1.
// Host-specific verification, NOT a cross-libc rand portability assertion.
struct GlibcRand {
    uint32_t state[31]; int f=3,r=0;
    GlibcRand() {
        int64_t s=1; state[0]=1;
        for(int i=1;i<31;++i) { s=(s*16807)%2147483647; state[i]=uint32_t(s); }
        for(int i=0;i<310;++i) next();
    }
    uint32_t next() {
        uint32_t sum=state[f]+state[r]; state[f]=sum;
        f=(f+1)%31; r=(r+1)%31; return sum>>1;
    }
};
struct Error {
    const char* name; long double tolerance,maximum=0; size_t at=0,bad=0;
    void add(float actual,long double ideal,size_t i) {
        ++checks;
        long double e=std::fabs((long double)actual-ideal);
        if(!std::isfinite(actual)||!std::isfinite(ideal)||e>tolerance) ++bad;
        if(e>maximum) { maximum=e; at=i; }
    }
    void finish(bool gate=true) {
        std::printf("LD %-17s max_abs=%.12Lg at=%zu tolerance=%.12Lg bad=%zu %s\n",
            name,maximum,at,tolerance,bad,gate?"GATE":"DIAGNOSTIC");
        if(gate) failures+=bad;
    }
};
int main(int argc,char**argv) {
  try {
    if(argc!=8) throw std::runtime_error("check CAPTURE B C H W GROUPS REPEAT");
    int B=std::stoi(argv[2]),C=std::stoi(argv[3]),H=std::stoi(argv[4]),W=std::stoi(argv[5]);
    int G=std::stoi(argv[6]),repeat=std::stoi(argv[7]),S=H*W,K=C/G,M=K*S;
    size_t N=size_t(B)*C*S,Q=size_t(B)*G;
    std::string dir=std::string(argv[1])+"/"+argv[2]+"_"+argv[3]+"_"+argv[4]+"_"+argv[5]+"_"+argv[6];
    auto x=read(dir,"x",N),w=read(dir,"weight",C),bias=read(dir,"bias",C),dy=read(dir,"dout",N);
    auto y=read(dir,"out",N),dx=read(dir,"dx",N),mean=read(dir,"mean",Q),rstd=read(dir,"rstd",Q),variance=read(dir,"variance",Q);
    auto dw0=read(dir,"initial_dweight",C),db0=read(dir,"initial_dbias",C);
    auto dw1=read(dir,"final_dweight",C),db1=read(dir,"final_dbias",C);
    require(RAND_MAX==2147483647,"host glibc RAND_MAX");
    std::srand(0); GlibcRand rng;
    for(const auto* a : {&x,&w,&bias,&dy}) for(float actual:*a) {
        uint32_t integer=rng.next();
        require(integer==uint32_t(std::rand()),"independent glibc recurrence vs source rand");
        float prescribed=float(integer)/float(RAND_MAX)*2.f-1.f;
        require(std::memcmp(&prescribed,&actual,4)==0,"ALL actual RNG float mapping/order");
        require(std::isfinite(actual)&&actual>=-1.f&&actual<=1.f,"RNG range");
    }
    std::vector<float> sy(N),sm(Q),sr(Q),sdx(N),sdw(C,0),sdb(C,0);
    groupnorm_forward_ref(x.data(),w.data(),bias.data(),sy.data(),sm.data(),sr.data(),B,C,S,G);
    exact(y,sy,"literal source forward"); exact(mean,sm,"literal source mean"); exact(rstd,sr,"literal source rstd");
    groupnorm_backward_ref(dy.data(),x.data(),sm.data(),sr.data(),w.data(),sdx.data(),sdw.data(),sdb.data(),B,C,S,G);
    exact(dx,sdx,"literal source initial dx"); exact(dw0,sdw,"literal source initial dw"); exact(db0,sdb,"literal source initial db");
    for(int i=0;i<repeat;++i)
        groupnorm_backward_ref(dy.data(),x.data(),sm.data(),sr.data(),w.data(),sdx.data(),sdw.data(),sdb.data(),B,C,S,G);
    exact(dx,sdx,"literal source final dx"); exact(dw1,sdw,"literal source final dw"); exact(db1,sdb,"literal source final db");
    std::printf("SOURCE all forward/stats and %d complete backward CPU calls bitwise checked\n",repeat+1);

    Error em{"mean",1e-2L},ev{"variance",1e-2L},er{"rstd",1e-2L},ey{"output",(long double)float(1e-2)},edx{"dx",1.L};
    Error edw0{"initial_dweight",(long double)float(1e-2)},edb0{"initial_dbias",(long double)float(1e-2)};
    Error edw1{"final_dweight",(long double)float(1e-2)},edb1{"final_dbias",(long double)float(1e-2)};
    std::vector<long double> dw(C,0),db(C,0);
    long double max_center=0,max_energy=0,max_dxsum=0;
    for(size_t q=0;q<Q;++q) {
        size_t start=q*M; int g=q%G;
        long double mu=0;
        for(int i=0;i<M;++i) mu+=(long double)x[start+i];
        mu/=M;
        long double centered_energy=0;
        for(int i=0;i<M;++i) { long double z=(long double)x[start+i]-mu; centered_energy+=z*z; }
        long double var=centered_energy/M;
        long double r=1/std::sqrt(var+(long double)float(1e-5));
        em.add(mean[q],mu,q); ev.add(variance[q],var,q); er.add(rstd[q],r,q);
        // Also prove the observer recorded the ORIGINAL raw FP32 variance.
        float fs=0,fs2=0;
        for(int i=0;i<M;++i) {float a=x[start+i];fs+=a;fs2+=a*a;}
        float fm=fs/M,fm2=fs2/M,fvar=fm2-fm*fm;
        require(!std::memcmp(&fvar,&variance[q],4),"actual FP32 raw-moment variance");
        long double sum_u=0,dot_center=0;
        for(int i=0;i<M;++i) {
            int c=g*K+i/S; size_t at=start+i;
            long double u=(long double)w[c]*dy[at];
            sum_u+=u; dot_center+=u*((long double)x[at]-mu);
        }
        long double center=0,energy=0,dxsum=0;
        for(int i=0;i<M;++i) {
            int c=g*K+i/S; size_t at=start+i;
            long double z=(long double)x[at]-mu,norm=z*r;
            long double expected=norm*w[c]+bias[c];
            long double grad=r*((long double)w[c]*dy[at]-sum_u/M-z*dot_center/(M*(var+(long double)float(1e-5))));
            ey.add(y[at],expected,at); edx.add(dx[at],grad,at);
            dw[c]+=(long double)dy[at]*norm;db[c]+=dy[at];
            long double observed_norm=((long double)x[at]-mean[q])*rstd[q];
            center+=observed_norm; energy+=observed_norm*observed_norm; dxsum+=dx[at];
        }
        max_center=std::max(max_center,std::fabs(center/M));
        max_energy=std::max(max_energy,std::fabs(energy/M-var/(var+(long double)float(1e-5))));
        max_dxsum=std::max(max_dxsum,std::fabs(dxsum/M));
        require(std::fabs(center/M)<=float(1e-2),"center identity");
        require(std::fabs(energy/M-var/(var+(long double)float(1e-5)))<=float(1e-2),"energy identity with epsilon");
        require(std::fabs(dxsum/M)<=1.L,"backward zero group-mean identity");
    }
    for(int c=0;c<C;++c) {
        edw0.add(dw0[c],dw[c],c);edb0.add(db0[c],db[c],c);
        edw1.add(dw1[c],dw[c]*((long double)repeat+1),c);edb1.add(db1[c],db[c]*((long double)repeat+1),c);
    }
    for(auto* e:{&em,&ev,&er,&ey,&edx,&edw0,&edb0,&edw1,&edb1}) e->finish();
    std::printf("IDENTITIES max_center=%.12Lg max_energy_gap=%.12Lg max_dx_mean=%.12Lg\n",max_center,max_energy,max_dxsum);
    std::printf("ALL checks=%llu failures=%llu\n",checks,failures);
    return failures?3:0;
  } catch(const std::exception& e) {std::fprintf(stderr,"ERROR %s\n",e.what());return 2;}
}
