#include "chi2.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <random>
#include <vector>
#include <algorithm>
#include <stdexcept>
#include <climits>
#include <string>
void source_generate(unsigned char*,size_t);
void source_target(unsigned,unsigned,int,int,const unsigned char*,float*,ColumnState*);
void source_vanilla(unsigned,unsigned,int,int,const unsigned char*,float*);
float source_statistic(const int*,const int*);
static uint64_t assertions=0,source_values=0,math_values=0;
static long double max_math=0,max_vanilla_gap=0;
static void need(bool ok,const char* why){++assertions;if(!ok)throw std::runtime_error(why);}
static bool bits(float a,float b){return memcmp(&a,&b,4)==0;}
using U128=unsigned __int128;
struct Fraction {U128 n=0,d=1;};
static U128 gcd(U128 a,U128 b){while(b){U128 r=a%b;a=b;b=r;}return a;}
static U128 mul(U128 a,U128 b){if(b&&a>~U128(0)/b)throw std::runtime_error("test rational range exceeded");return a*b;}
static Fraction reduce(Fraction f){U128 g=gcd(f.n,f.d);f.n/=g;f.d/=g;return f;}
static Fraction plus(Fraction a,Fraction b){U128 g=gcd(a.d,b.d),x=mul(a.n,b.d/g),y=mul(b.n,a.d/g);if(x>~U128(0)-y)throw std::runtime_error("test rational sum range");return reduce({x+y,mul(a.d,b.d/g)});}
// Exact rational SOURCE formula. No FP32 expected-count calculation is reused.
static Fraction rational(const ColumnState& s,bool offset=true) {
  uint64_t A=0,B=0;for(int p=0;p<3;++p){need(s.cases[p]>0&&s.controls[p]>0,"pseudocount positivity/zero denominator");A+=s.cases[p];B+=s.controls[p];}
  uint64_t P=A+unsigned(offset),Q=B+unsigned(offset);Fraction sum;
  for(int p=0;p<3;++p){int64_t delta=int64_t(Q)*s.cases[p]-int64_t(P)*s.controls[p];uint64_t absdelta=delta<0?uint64_t(-delta):uint64_t(delta);sum=plus(sum,reduce({mul(absdelta,absdelta),uint64_t(s.cases[p])+s.controls[p]}));}
  sum.d=mul(sum.d,mul(P,Q));return reduce(sum);
}
static long double value(Fraction f){return static_cast<long double>(f.n)/static_cast<long double>(f.d);}
static void initial_counts(std::vector<ColumnState>& counts,unsigned cols){counts.assign(cols,{});for(auto& s:counts)for(int p=0;p<3;++p)s.cases[p]=s.controls[p]=1;}
static void tally_row(std::vector<ColumnState>& count,const unsigned char* data,unsigned row,const Config& c,bool generated) {
  for(unsigned col=0;col<c.cols;++col){unsigned y=data[col];if(generated)need(y>='0'&&y<='2',"whole source genotype domain");if(y<'0'||y>'2')continue;int p=y-'0';if(row<c.ncases)++count[col].cases[p];else if(row<uint64_t(c.ncases)+c.ncontrols)++count[col].controls[p];}
}
static std::vector<ColumnState> independent_counts(const unsigned char* data,const Config& c,bool generated){std::vector<ColumnState> count;initial_counts(count,c.cols);for(unsigned row=0;row<c.rows;++row)tally_row(count,data+size_t(row)*c.cols,row,c,generated);return count;}
static void verify_state(const ColumnState& actual,const ColumnState& count,float expected,bool strict_math=true) {
  for(int p=0;p<3;++p){++math_values;need(actual.cases[p]==count.cases[p]&&actual.controls[p]==count.controls[p],"every actual class tally vs independent row-major counts");}
  ++source_values;need(bits(actual.value,expected),"actual FP32 result differs literal original target");need(std::isfinite(actual.value)&&actual.value>=0,"source finite nonnegative statistic");
  long double ideal=value(rational(count));long double error=fabsl(actual.value-ideal);max_math=std::max(max_math,error);++math_values;if(strict_math)need(error<=1e-4L,"source arithmetic differs exact rational beyond original epsilon");
}
// Independent MT recurrence and libstdc++13 multiply-high rejection projection.
static uint32_t mt[624];static unsigned mtindex=624;
static void mtseed(uint32_t seed){mt[0]=seed;for(unsigned i=1;i<624;++i)mt[i]=1812433253u*(mt[i-1]^(mt[i-1]>>30))+i;mtindex=624;}
static uint32_t draw(){if(mtindex==624){for(unsigned i=0;i<624;++i){uint32_t y=(mt[i]&0x80000000u)|(mt[(i+1)%624]&0x7fffffffu);mt[i]=mt[(i+397)%624]^(y>>1)^((y&1)*0x9908b0dfu);}mtindex=0;}uint32_t y=mt[mtindex++];y^=y>>11;y^=(y<<7)&0x9d2c5680u;y^=(y<<15)&0xefc60000u;return y^(y>>18);}
static unsigned projection(){uint64_t p;do{p=uint64_t(draw())*3;}while(uint32_t(p)<1);return unsigned(p>>32);}
static void rng_fixture(){mtseed(5489);const uint32_t known[]={3499211612u,581869302u,3890346734u,3586334585u,545404204u};for(uint32_t x:known)need(draw()==x,"published MT vector");std::mt19937 g(19937);mtseed(19937);for(int i=0;i<10000;++i)need(g()==draw(),"source seed independent MT recurrence");g.seed(19937);mtseed(19937);std::uniform_int_distribution<> d(0,2);for(int i=0;i<100000;++i)need(unsigned(d(g))==projection(),"source uniform ASCII mapping/rejection");}
static void identities(){
  ColumnState s={{1,1,1},{11,11,11},0};Fraction exact=rational(s);need(exact.n==25&&exact.d==136,"unequal proportional source baseline25/136");need(rational(s,false).n==0,"vanilla proportional identity differs SOURCE");need(fabsl(source_statistic(s.cases,s.controls)-value(exact))<=1e-4L,"unequal extra1 source arithmetic");
  for(int i=1;i<=30;++i){ColumnState t={{i,2*i,3*i},{i,2*i,3*i},0};need(rational(t).n==0,"equal identical source histogram identity");need(source_statistic(t.cases,t.controls)==0,"source FP32 identical small histograms");t.controls[0]+=7;t.controls[2]+=2;need(bits(source_statistic(t.cases,t.controls),source_statistic(t.controls,t.cases)),"source case-control symmetry");long double A=6*i,B=A+9,P=A+1,Q=B+1,U=A+B,T=P+Q;long double decomposition=A*B*T*T/(P*Q*U*U)*value(rational(t,false))+(A-B)*(A-B)/(P*Q*U);need(fabsl(value(rational(t))-decomposition)<1e-12L,"exact source-vs-vanilla decomposition");}
  ColumnState a={{2,4,6},{7,1,2},0},b=a;for(int p=0;p<3;++p){b.cases[p]*=4;b.controls[p]*=4;}need(fabsl(value(rational(b,false))-4*value(rational(a,false)))<1e-12L,"ordinary smoothed-count scaling identity");need(fabsl(value(rational(b))-4*value(rational(a)))>1e-4L,"extra1 source scaling must NOT falsely claim homogeneity");
  const ColumnState probes[]={{{10000001,1,1},{1,10000001,1},0},{{16777217,1,1},{1,16777217,1},0}};
  for(const auto& t:probes){float fp=source_statistic(t.cases,t.controls);long double exact_value=value(rational(t));fprintf(stderr,"FP32 LARGE-COUNT DIAGNOSTIC source=%.12g exact_rational=%.15Lg abs=%.12Lg (not forced inside1e-4/no precision workaround)\n",fp,exact_value,fabsl(fp-exact_value));need(std::isfinite(fp)&&fp>=0,"source large-count finite diagnostic");}
}
static void fixtures(){rng_fixture();identities();
  for(unsigned cols:{1u,2u,15u,16u,17u,255u,256u,257u,513u})for(unsigned nc:{0u,1u,3u,17u})for(unsigned nn:{0u,1u,7u})for(unsigned threads:{1u,7u,16u,255u,256u,257u}){
    Config c={nc+nn+2,cols,nc,nn,threads,2};std::vector<unsigned char> data(size_t(c.rows)*cols);for(size_t i=0;i<data.size();++i)data[i]=i%11==0?'X':static_cast<unsigned char>('0'+(i*17+i/cols)%3);std::vector<float> gold(cols),out(cols+2,-123),vanilla(cols);std::vector<ColumnState> target(cols),state(cols);source_target(c.rows,cols,nc,nn,data.data(),gold.data(),target.data());source_vanilla(c.rows,cols,nc,nn,data.data(),vanilla.data());auto math=independent_counts(data.data(),c,false);work=Work{};
    for(unsigned r=0;r<c.repeat;++r){chi2_kernel(c.rows,cols,nc,nn,threads,data.data(),out.data()+1,state.data());need(out.front()==-123&&out.back()==-123,"tail/output guards");for(unsigned col=0;col<cols;++col){need(bits(out[col+1],state[col].value),"actual output export");verify_state(state[col],math[col],gold[col]);}}
    uint64_t groups=(uint64_t(cols)+threads-1)/threads;need(work.calls==2&&work.teams==groups*2&&work.lanes==groups*threads*2&&work.columns==uint64_t(cols)*2&&work.reads==uint64_t(cols)*(nc+nn)*2,"every physical logical team/lane/row/call fixture");
  }
  float a[]={0,1,2},b[]={0,1,2};need(native_verify(a,b,3),"native verify valid");b[1]=NAN;need(!native_verify(a,b,3),"native verify NaN rejection");b[1]=INFINITY;need(!native_verify(a,b,3),"native verify Inf rejection");b[1]=2;need(!native_verify(a,b,3),"native verify mismatch rejection");
  fprintf(stderr,"Bounded source/rational/unequal/pseudocount/zero-denominator/symmetry/scaling/RNG/tail/count fixtures PASS max_abs=%.12Lg\n",max_math);
}
static void get(FILE* f,void* p,size_t size,size_t n){if(fread(p,size,n,f)!=n)throw std::runtime_error("short complete Chi2 artifact");}
static void put(FILE* f,const void* p,size_t size,size_t n){if(fwrite(p,size,n,f)!=n)throw std::runtime_error("write Chi2 oracle");}
static void write_oracle(const char* path,const Config& c,const std::vector<ColumnState>& states,const std::vector<float>& vanilla,const OracleStats& stats){FILE* f=fopen(path,"wbx");if(!f)throw std::runtime_error("oracle path must be new");DiskHeader h={0x4f434832,1,c,uint64_t(c.rows)*c.cols};put(f,&h,sizeof(h),1);put(f,states.data(),sizeof(ColumnState),states.size());put(f,vanilla.data(),4,vanilla.size());put(f,&stats,sizeof(stats),1);if(fclose(f))throw std::runtime_error("oracle close failed");}
static void prepare(const char* path){Config c={4000,400000,2000,2000,256,1000};size_t size=size_t(c.rows)*c.cols;std::vector<unsigned char> data(size);fprintf(stderr,"PREP original full input generation bytes=%zu seed19937 ASCII uniform0..2\n",size);source_generate(data.data(),size);std::vector<float> gold(c.cols),vanilla(c.cols);std::vector<ColumnState> target(c.cols);fprintf(stderr,"PREP literal original source target all400000columns\n");source_target(c.rows,c.cols,c.ncases,c.ncontrols,data.data(),gold.data(),target.data());fprintf(stderr,"PREP actual read-only native reference.h all400000columns\n");source_vanilla(c.rows,c.cols,c.ncases,c.ncontrols,data.data(),vanilla.data());fprintf(stderr,"PREP independent row-major counts/exact rational all1600000000genotypes\n");auto math=independent_counts(data.data(),c,true);for(unsigned i=0;i<c.cols;++i){verify_state(target[i],math[i],gold[i]);need(bits(target[i].value,vanilla[i]),"balanced standard target/native helper exact equality");max_vanilla_gap=std::max(max_vanilla_gap,fabsl((long double)target[i].value-vanilla[i]));}OracleStats stats={double(max_math),double(max_vanilla_gap),c.cols,size};write_oracle(path,c,target,vanilla,stats);fprintf(stderr,"PREP FULL SOURCE/INDEPENDENT PASS cols=%u input_bytes=%zu max_FP32_vs_exact_rational=%.12Lg helper_gap=%.12Lg; streaming ALL input bytes to SHA256 (not a reduced native run)\n",c.cols,size,max_math,max_vanilla_gap);put(stdout,data.data(),1,size);}
static void artifact(const char* path,const char* opath,bool standard){FILE* o=fopen(opath,"rb");if(!o)throw std::runtime_error("oracle open failed");DiskHeader oh;get(o,&oh,sizeof(oh),1);need(oh.magic==0x4f434832&&oh.version==1,"oracle format");Config c=oh.config;std::vector<ColumnState> expected(c.cols);std::vector<float> helper(c.cols);OracleStats stats;get(o,expected.data(),sizeof(ColumnState),c.cols);get(o,helper.data(),4,c.cols);get(o,&stats,sizeof(stats),1);need(fgetc(o)==EOF,"oracle trailing bytes");fclose(o);if(standard)need(c.rows==4000&&c.cols==400000&&c.ncases==2000&&c.ncontrols==2000&&c.threads==256&&c.repeat==1000,"not original six-argument standard");FILE* f=fopen(path,"rb");if(!f)throw std::runtime_error("capture open failed");DiskHeader h;get(f,&h,sizeof(h),1);need(h.magic==0x43484932&&h.version==1&&memcmp(&h.config,&c,sizeof(c))==0&&h.bytes==uint64_t(c.rows)*c.cols,"capture original layout");std::vector<ColumnState> math;initial_counts(math,c.cols);std::vector<unsigned char> row(c.cols);for(unsigned r=0;r<c.rows;++r){get(f,row.data(),1,c.cols);tally_row(math,row.data(),r,c,true);}for(unsigned i=0;i<c.cols;++i)verify_state(expected[i],math[i],expected[i].value);std::vector<ColumnState> current(c.cols);std::vector<unsigned char> mask((size_t(c.cols)+7)/8);Work w;
  for(unsigned iteration=0;iteration<c.repeat;++iteration){uint32_t rec[4];get(f,rec,4,4);get(f,&w,sizeof(w),1);need(rec[0]==2&&rec[1]==iteration&&rec[2]<=c.cols&&rec[3]==(iteration?mask.size():0),"complete unsampled lossless call record");uint64_t calls=iteration+1,groups=(uint64_t(c.cols)+c.threads-1)/c.threads;need(w.calls==calls&&w.teams==calls*groups&&w.lanes==calls*groups*c.threads&&w.columns==calls*c.cols&&w.reads==calls*c.cols*(uint64_t(c.ncases)+c.ncontrols),"all original physical calls/logical lanes/row reads");unsigned changed=0;if(!iteration){need(rec[2]==c.cols,"first call full states");get(f,current.data(),sizeof(ColumnState),c.cols);changed=c.cols;}else{get(f,mask.data(),1,mask.size());for(unsigned i=0;i<c.cols;++i)if(mask[i/8]&(1u<<(i%8))){get(f,&current[i],sizeof(ColumnState),1);++changed;}}need(changed==rec[2],"lossless mask payload count");for(unsigned i=0;i<c.cols;++i){source_values+=7;need(memcmp(&current[i],&expected[i],sizeof(ColumnState))==0,"EVERY actual decoded output/count vs source+independent full oracle");}if((iteration+1)%100==0||iteration==0)fprintf(stderr,"ACTUAL all-column source/math call%u/%u PASS\n",iteration+1,c.repeat);}
  uint32_t end[3];get(f,end,4,3);need(end[0]==3&&end[2]==c.repeat,"final complete native receipt");std::vector<float> actual_helper(c.cols);get(f,actual_helper.data(),4,c.cols);Work final;uint64_t observed;get(f,&final,sizeof(final),1);get(f,&observed,8,1);need(memcmp(&w,&final,sizeof(w))==0&&observed==uint64_t(c.cols)*7*c.repeat,"all native observer source checks");for(unsigned i=0;i<c.cols;++i)need(bits(actual_helper[i],helper[i]),"all actual native reference.h results");need(end[1]==0,"original standard native epsilon verification failed");need(fgetc(f)==EOF,"trailing/missing full artifact bytes");fclose(f);fprintf(stderr,"FULL ACTUAL SOURCE/INDEPENDENT PASS calls=%u columns_per_call=%u decoded_fields=%llu input_bytes=%llu original_epsilon=1e-4 max_source_FP32_vs_rational=%.12g\n",c.repeat,c.cols,(unsigned long long)observed,(unsigned long long)h.bytes,stats.max_source_math);
}
static void codec(const char* prefix){
  Config c={6,257,3,3,256,3};std::vector<unsigned char> data(size_t(c.rows)*c.cols);source_generate(data.data(),data.size());
  std::vector<float> gold(c.cols),helper(c.cols),out(c.cols);std::vector<ColumnState> target(c.cols);
  source_target(c.rows,c.cols,c.ncases,c.ncontrols,data.data(),gold.data(),target.data());source_vanilla(c.rows,c.cols,c.ncases,c.ncontrols,data.data(),helper.data());
  auto counts=independent_counts(data.data(),c,true);for(unsigned i=0;i<c.cols;++i)verify_state(target[i],counts[i],gold[i]);
  std::string oracle=std::string(prefix)+".oracle",capture=std::string(prefix)+".bin";
  write_oracle(oracle.c_str(),c,target,helper,{double(max_math),0,c.cols,data.size()});
  setenv("CHI2_ORACLE",oracle.c_str(),1);setenv("CHI2_DUMP",capture.c_str(),1);
  ColumnState* states=capture_begin(c,data.data());work=Work{};
  for(unsigned r=0;r<c.repeat;++r){chi2_kernel(c.rows,c.cols,c.ncases,c.ncontrols,c.threads,data.data(),out.data(),states);capture_call(out.data(),r);}
  capture_end(helper.data(),!native_verify(helper.data(),out.data(),c.cols));artifact(capture.c_str(),oracle.c_str(),false);
}
int main(int argc,char**argv){try{if(argc==1)fixtures();else if(argc==3&&!strcmp(argv[1],"--prepare"))prepare(argv[2]);else if(argc==3&&!strcmp(argv[1],"--codec"))codec(argv[2]);else if(argc==4&&(!strcmp(argv[1],"--standard")||!strcmp(argv[1],"--artifact")))artifact(argv[2],argv[3],!strcmp(argv[1],"--standard"));else throw std::runtime_error("usage: check [--prepare new-oracle | --codec new-prefix | --standard capture oracle]");fprintf(stderr,"Chi2 gates PASS assertions=%llu source_values=%llu math_values=%llu\n",(unsigned long long)assertions,(unsigned long long)source_values,(unsigned long long)math_values);return 0;}catch(const std::exception& e){fprintf(stderr,"Chi2 check FAIL: %s assertions=%llu\n",e.what(),(unsigned long long)assertions);return 1;}}
