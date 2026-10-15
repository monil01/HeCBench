#include "functions.h"
#include "math_oracle.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <random>
#include <cfenv>
void source_omp(const float*,const float*,int32_t,int32_t,int,bool,float*,int32_t*);
void source_cuda(const float*,const float*,int32_t,int32_t,int,bool,float*,int32_t*);
void source_reference(const float*,const float*,int32_t,int32_t,int,bool,float*,int32_t*);
static uint64_t checks=0,standard_counts[3]={},source_nonfinite=0,real_zp_drift=0;
static long double worst_relative=0;
static void ck(bool ok,const char*why){++checks;if(!ok){std::fprintf(stderr,"FAIL %s check=%llu\n",why,(unsigned long long)checks);std::exit(1);}}
static void fixtures(){
 const float d=std::numeric_limits<float>::denorm_min(),m=std::numeric_limits<float>::min(),f=std::numeric_limits<float>::max();
 float lo[]={0,-0.f,0,-1,-1,0,1,0.1f,-0.3f,-1,-100,d,-d,-m,-f,-5,-1,2,-2};
 float hi[]={0,0,-0.f,1,0,1,-1,0.3f,-0.1f,100,1,d,d,m,f,5,0.5f,3,-3};
 int n=sizeof lo/sizeof lo[0];
 std::vector<float>a(n),b(n),c(n),r(n),s(n);std::vector<int32_t>za(n),zb(n),zc(n),zr(n),zs(n);
 for(bool sparse:{false,true})for(int range=0;range<3;++range){
  int qlo=range==0?-127:range==1?-128:0,qhi=range==2?255:127;
  zero_point(lo,hi,qlo,qhi,n,sparse,a.data(),za.data());
  source_omp(lo,hi,qlo,qhi,n,sparse,b.data(),zb.data());
  source_cuda(lo,hi,qlo,qhi,n,sparse,c.data(),zc.data());
  reference(lo,hi,qlo,qhi,n,sparse,r.data(),zr.data());
  source_reference(lo,hi,qlo,qhi,n,sparse,s.data(),zs.data());
  for(int i=0;i<n;++i){
   Math expected=mathematical(lo[i],hi[i],qlo,qhi,sparse);
   ck(word(a[i])==word(b[i])&&za[i]==zb[i],"fixture OMP exact");
   ck(word(a[i])==word(c[i])&&za[i]==zc[i],"fixture CUDA-source exact");
   ck(word(r[i])==word(s[i])&&zr[i]==zs[i],"literal reference exact");
   ck(word(a[i])==word(expected.scale)&&za[i]==expected.zp,"independent staged IEEE fixture");
   if(!std::isfinite(a[i]))++source_nonfinite;
   if(za[i]!=expected.real_zp)++real_zp_drift;
  }
 }
 ck(even_integer(0.5L)==0&&even_integer(1.5L)==2&&even_integer(-0.5L)==0&&even_integer(-1.5L)==-2,"independent RNE ties");
 // Source error additions swallow positive subnormal /0.1, tying at127.
 Math tiny=mathematical(d,d,-127,127,true);ck(tiny.zp==127&&tiny.real_zp==-127,"known source endpoint precision limit");
 // Zero interval selects FROM MAX on an exact error tie, not zp=0.
 Math empty=mathematical(1,-1,-127,127,true);ck(empty.zp==127,"reversed input zero interval tie");
}
static float rng_value(uint64_t&state){
 state=(16807ULL*state)%2147483647ULL;
 // Independently derived libstdc++ minstd_rand0 / generate_canonical<float>.
 float numerator=float(state-1),denominator=float(2147483646ULL);
 float u=numerator/denominator;
 if(u>=1)u=std::nextafter(1.f,0.f);
 return u*2.f-1.f;
}
int main(int argc,char**argv){
 ck(std::fegetround()==FE_TONEAREST,"RNE precondition");fixtures();
 if(argc==2){
  FILE*f=std::fopen(argv[1],"rb");ck(f!=nullptr,"capture open");uint64_t h[4];ck(std::fread(h,sizeof h,1,f)==1,"header read");
  ck(h[0]==0x5a50303030303031ULL&&h[1]>0&&h[1]<=INT32_MAX&&h[2]==6&&h[3]==4,"header schema");
  ck(std::fseek(f,0,SEEK_END)==0&&std::ftell(f)==long(32+24*h[1])&&std::fseek(f,32,SEEK_SET)==0,"exact file extent before allocation");
  size_t n=h[1];std::vector<float>lo(n),hi(n),a(n),r(n);std::vector<int32_t>za(n),zr(n);
  void*fields[]={lo.data(),hi.data(),a.data(),za.data(),r.data(),zr.data()};
  for(void*p:fields)ck(std::fread(p,4,n,f)==n,"full field read");
  ck(std::fgetc(f)==EOF,"no trailing");ck(std::fclose(f)==0,"capture close");
  uint64_t state=123;
  const size_t chunk=4096;float b[chunk],c[chunk],s[chunk];int32_t zb[chunk],zc[chunk],zs[chunk];
  for(size_t offset=0;offset<n;offset+=chunk){
   int count=int(std::min(chunk,n-offset));
   source_omp(lo.data()+offset,hi.data()+offset,-127,127,count,true,b,zb);
   source_cuda(lo.data()+offset,hi.data()+offset,-127,127,count,true,c,zc);
   source_reference(lo.data()+offset,hi.data()+offset,-127,127,count,true,s,zs);
   for(int j=0;j<count;++j){size_t i=offset+j;
    ck(word(lo[i])==word(rng_value(state)),"independent min raw draw");
    ck(word(hi[i])==word(rng_value(state)),"independent max raw draw");
    ck(word(a[i])==word(b[j])&&za[i]==zb[j],"actual OMP source");
    ck(word(a[i])==word(c[j])&&za[i]==zc[j],"actual CUDA source");
    ck(word(r[i])==word(s[j])&&zr[i]==zs[j],"actual reference source");
    ck(word(a[i])==word(r[i])&&za[i]==zr[i],"strict native fields (additional bit check)");
    Math m=mathematical(lo[i],hi[i],-127,127,true);
    ck(word(a[i])==word(m.scale)&&za[i]==m.zp,"actual independent IEEE stages");
    ck(std::isfinite(a[i])&&a[i]>0&&za[i]>=-127&&za[i]<=127,"actual finite scale/grid");
    ck(za[i]==m.real_zp,"actual exact-real nudge");
    long double relative=std::fabs((static_cast<long double>(a[i])-m.real_scale)/m.real_scale);
    if(relative>worst_relative)worst_relative=relative;
    // Derived IEEE error envelope for normal standard inputs, not a replacement
    // native tolerance: ratio, endpoint and final-scale FP32 roundings <=4eps.
    ck(relative<=4.L*std::numeric_limits<float>::epsilon(),"actual IEEE real-range forward error bound");
    ++standard_counts[za[i]==-127?0:za[i]==0?1:2];
   }
  }
  std::printf("actual_size=%zu independent_raw_draws=%zu zp[-127,0,127]=[%llu,%llu,%llu] max_real_relative_error=%.12Lg\n",n,2*n,(unsigned long long)standard_counts[0],(unsigned long long)standard_counts[1],(unsigned long long)standard_counts[2],worst_relative);
 }
 std::printf("controlled_fixture_source_nonfinite=%llu controlled_exact_real_zp_drift=%llu (source limits retained, outside generated standard domain)\n",(unsigned long long)source_nonfinite,(unsigned long long)real_zp_drift);
 std::printf("PASS full source fields + independent range/IEEE/RNG math; checks=%llu\n",(unsigned long long)checks);
}
