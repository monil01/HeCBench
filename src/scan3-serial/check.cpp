#include "scan.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <climits>
#include <cfloat>
#include <vector>
#include <algorithm>
#include <stdexcept>
void source_fill(float*,int);
void source_reference(float*,const float*,unsigned);
bool source_compare(const float*,const float*,int);
static uint64_t assertions=0,source_fields=0,math_fields=0;
static void need(bool yes,const char* why){++assertions;if(!yes)throw std::runtime_error(why);}
static bool same(float a,float b){return memcmp(&a,&b,4)==0;}
// Independent glibc additive-feedback31/sep3 generator with Park-Miller seed.
static uint32_t rng[31];static unsigned front=3,rear=0;
static uint32_t draw(){uint32_t x=rng[front]+rng[rear];rng[front]=x;front=(front+1)%31;rear=(rear+1)%31;return x>>1;}
static void seed(unsigned s){rng[0]=s?s:1;for(unsigned i=1;i<31;++i)rng[i]=(uint64_t(rng[i-1])*16807)%2147483647;front=3;rear=0;for(int i=0;i<310;++i)draw();}
// Source is rand()/2^23 on this host, rounded to nearest-even binary32.
// Round the integer significand ourselves, rather than casting source double.
static float projected(uint32_t r){unsigned shift=0;while((r>>shift)>=16777216u)++shift;uint32_t q=r>>shift;if(shift){uint32_t low=r&((1u<<shift)-1),half=1u<<(shift-1);if(low>half||(low==half&&(q&1)))++q;}return std::ldexp(float(q),int(shift)-23);}
static void check_rng(const float* input,unsigned n){need(RAND_MAX==2147483647,"source RNG host RAND_MAX authority");seed(123);for(unsigned i=0;i<n;++i){need(same(input[i],projected(draw())),"EVERY actual input vs independent RNG recurrence/round-even projection");need(input[i]>=0&&input[i]<=256,"actual source input range");}}
struct Quality{long double max_abs=0,max_rel=0,squared_error=0,squared_ideal=0;uint64_t total_units=0;};
static Quality mathematics(const float* in,const float* out,unsigned n,bool dyadic){
  Quality q;long double ideal=0;
  need(out[0]==0,"exclusive initial zero including index skipped by native compare");
  for(unsigned i=0;i<n;++i){
    need(std::isfinite(in[i])&&std::isfinite(out[i]),"full actual finite input/output");
    if(dyadic)ideal=static_cast<long double>(q.total_units)/8388608.L;
    long double e=fabsl(static_cast<long double>(out[i])-ideal);q.max_abs=std::max(q.max_abs,e);if(ideal)q.max_rel=std::max(q.max_rel,e/fabsl(ideal));q.squared_error+=e*e;q.squared_ideal+=ideal*ideal;
    if(i){long double exact_step=static_cast<long double>(out[i-1])+in[i-1];long double up=std::nextafter(out[i],INFINITY)-static_cast<long double>(out[i]);long double down=static_cast<long double>(out[i])-std::nextafter(out[i],-INFINITY);need(fabsl(exact_step-out[i])<=std::max(up,down)*0.5L,"EVERY actual local prefix residual within FP32 half-ULP rounding bound");}
    if(dyadic){long double units=static_cast<long double>(in[i])*8388608.L;need(units==floorl(units)&&units>=0,"exact dyadic integer-prefix authority");q.total_units+=uint64_t(units);}else ideal+=in[i];
    ++math_fields;
  }
  return q;
}
static void fixture(const std::vector<float>& in,bool finite=true){unsigned n=in.size();std::vector<float> ref(n),out(n+2,-999);source_reference(ref.data(),in.data(),n);work=Work{};
  for(int family=0;family<2;++family){if(family)cub_scalar(out.data()+1,in.data(),n);else thrust_scalar(out.data()+1,in.data(),n);need(out.front()==-999&&out.back()==-999,"scan output boundary guards");for(unsigned i=0;i<n;++i){need(same(out[i+1],ref[i]),"actual scalar families vs literal source CPU");++source_fields;}if(finite)mathematics(in.data(),out.data()+1,n,false);}
  need(work.thrust_calls==1&&work.cub_queries==1&&work.cub_allocs==1&&work.cub_calls==1&&work.cub_frees==1&&work.additions==2*(n-1)&&work.workspace_writes==n&&work.published==2*n,"actual family/query/allocate/participating workspace/publish/free coverage");
}
static void fixtures(){need(FLT_RADIX==2&&FLT_MANT_DIG==24&&sizeof(float)==4&&LDBL_MANT_DIG>=64,"FP32/exact-dyadic LD host authority");need(projected(16777217)==2.f,"independent halfway-to-even down");need(projected(16777219)==std::nextafter(std::nextafter(2.f,INFINITY),INFINITY),"independent halfway-to-even up");need(projected(2147483647)==256.f,"source float rounding can reach256");seed(1);need(draw()==1804289383,"known glibc seed1 draw");seed(123);for(uint32_t x:{128959393u,1692901013u,436085873u,748533630u,776550279u})need(draw()==x,"known seed123 raw RNG vector");std::vector<float> random(100000);source_fill(random.data(),random.size());check_rng(random.data(),random.size());
  for(unsigned n:{1u,2u,3u,7u,15u,16u,17u,255u,256u,257u,511u,1024u,4097u}){
    std::vector<float> in(n);fixture(in);std::fill(in.begin(),in.end(),1.f);fixture(in);
    for(unsigned i=0;i<n;++i)in[i]=float(i%7)-3;
    fixture(in);
    std::fill(in.begin(),in.end(),0);in[0]=7;fixture(in);in[0]=0;in[n-1]=11;fixture(in);
    // Integer prefix and partition identities computed in integer arithmetic.
    for(unsigned i=0;i<n;++i)in[i]=i%5;
    std::vector<float> out(n);thrust_scalar(out.data(),in.data(),n);int64_t prefix=0;for(unsigned i=0;i<n;++i){need(out[i]==prefix,"known exact integer exclusive prefix");if(i)need(out[i]-out[i-1]==in[i-1],"exact telescoping adjacent-prefix identity");prefix+=int(in[i]);}
    unsigned mid=n/2;int64_t left=0,right=0;for(unsigned i=0;i<mid;++i)left+=int(in[i]);for(unsigned i=mid;i+1<n;++i)right+=int(in[i]);need(out[n-1]==(mid==n?prefix:left+right),"exact partition-of-prefix identity");
  }
  fixture({16777216.f,1.f,-16777216.f,1.f}); // diagnostic cancellation, not widened production precision
  fixture({FLT_MAX,FLT_MAX,0},false);
  float zero[]={0,0,0},a[]={0,1,2},nan[]={0,NAN,2},bad[]={0,1,3};need(!source_compare(zero,zero,3),"native source zero norm FAIL preserved");need(source_compare(a,a,3),"source native exact valid");need(!source_compare(a,nan,3)&&!source_compare(a,bad,3),"native nonfinite/mismatch rejection");
  fprintf(stderr,"BOUNDED source/RNG/prefix/partition/impulse/zero/overflow/cancellation/workspace fixtures PASS\n");
}
static void get(FILE* f,void* p,size_t bytes){if(fread(p,1,bytes,f)!=bytes)throw std::runtime_error("truncated actual capture");}
static void receipt(const Work& w,unsigned family,unsigned iteration,unsigned n,unsigned repeat){uint64_t t=family==0?1:family==1?uint64_t(iteration)+2:uint64_t(repeat)+1;uint64_t c=family==2?uint64_t(iteration)+1:0;need(w.thrust_calls==t&&w.cub_queries==c&&w.cub_allocs==c&&w.cub_calls==c&&w.cub_frees==c&&w.additions==(t+c)*(n-1)&&w.workspace_writes==c*n&&w.published==(t+c)*n,"ALL physical calls/additions/real CUB workspace lifecycle receipt");}
static void artifact(const char* path,bool standard){need(FLT_RADIX==2&&FLT_MANT_DIG==24&&sizeof(float)==4&&LDBL_MANT_DIG>=64,"FP32/exact-dyadic LD host authority");FILE* f=fopen(path,"rb");if(!f)throw std::runtime_error("capture open failed");uint32_t h[4];get(f,h,sizeof(h));need(h[0]==0x53434e33&&h[1]==1&&h[2]>0&&h[3]>0,"capture format/dimensions");unsigned n=h[2],repeat=h[3];if(standard)need(n==33554432&&repeat==1000,"original1000 33554432 standard required");std::vector<float> input(n),native_ref(n),source(n),current(n);get(f,input.data(),size_t(n)*4);get(f,native_ref.data(),size_t(n)*4);check_rng(input.data(),n);source_fill(source.data(),n);need(!memcmp(source.data(),input.data(),size_t(n)*4),"EVERY actual RNG input vs read-only source helper");source_fields+=n;source_reference(source.data(),input.data(),n);need(!memcmp(source.data(),native_ref.data(),size_t(n)*4),"EVERY actual native CPU field vs literal original source");source_fields+=n;Quality q=mathematics(input.data(),native_ref.data(),n,true);uint64_t compared=0;Work w;
  for(unsigned family=0;family<3;++family)for(unsigned iteration=0;iteration<(family?repeat:1);++iteration){uint32_t rec[4];get(f,rec,sizeof(rec));get(f,&w,sizeof(w));need(rec[0]==family&&rec[1]==iteration&&(rec[2]==0||rec[2]==n)&&rec[3]==0,"all actual output records lossless order");if(!family)need(rec[2]==n,"warmup complete first output");if(rec[2])get(f,current.data(),size_t(n)*4);receipt(w,family,iteration,n,repeat);need(!memcmp(current.data(),source.data(),size_t(n)*4),"EVERY decoded actual output canonical FP32 source exact");compared+=n;source_fields+=n;if(family&&((iteration+1)%100==0||iteration==0))fprintf(stderr,"FULL actual family%u call%u/%u all%uoutputs PASS\n",family,iteration+1,repeat,n);}
  uint32_t end[4];get(f,end,sizeof(end));Work final;uint64_t count;get(f,&final,sizeof(final));get(f,&count,8);need(end[0]==3&&end[1]==unsigned(source_compare(current.data(),native_ref.data(),n))&&end[2]==end[1]&&end[3]==0,"actual final native source verdicts preserved");if(standard)need(end[1]==1,"original native standard FAIL");need(!memcmp(&w,&final,sizeof(w))&&count==compared&&count==(uint64_t(repeat)*2+1)*n,"all actual output fields/calls complete");need(fgetc(f)==EOF,"capture trailing bytes");fclose(f);
  long double relative=sqrtl(q.squared_error/q.squared_ideal);fprintf(stderr,"FULL SOURCE/INDEPENDENT PASS input=%u all_actual_outputs=%llu calls=%llu max_FP32_prefix_abs=%.12Lg max_prefix_relative=%.12Lg independent_LD_relative_L2=%.12Lg exact_input_sum=%.15Lg original_native_epsilon=0.001\n",n,(unsigned long long)compared,(unsigned long long)(uint64_t(repeat)*2+1),q.max_abs,q.max_rel,relative,(long double)q.total_units/8388608.L);
}
int main(int argc,char** argv){try{if(argc==1)fixtures();else if(argc==3&&(!strcmp(argv[1],"--standard")||!strcmp(argv[1],"--artifact")))artifact(argv[2],!strcmp(argv[1],"--standard"));else throw std::runtime_error("usage: check [--standard capture | --artifact capture]");fprintf(stderr,"Scan3 gates PASS assertions=%llu source_fields=%llu independent_prefix_fields=%llu\n",(unsigned long long)assertions,(unsigned long long)source_fields,(unsigned long long)math_fields);return 0;}catch(const std::exception& e){fprintf(stderr,"Scan3 check FAIL: %s\n",e.what());return 1;}}
