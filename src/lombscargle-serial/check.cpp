#include "lomb.hpp"
#include <cstdio>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <stdexcept>
void source_original(int,int,const float*,const float*,const float*,float*,float);
void source_states(int,int,const float*,const float*,const float*,float*,float,State*);
void source_inputs(Config,float*,float*,float*);
static uint64_t assertions=0,source_fields=0,math_fields=0;
static void need(bool ok,const char* why){++assertions;if(!ok)throw std::runtime_error(why);}
static bool same(float a,float b){return (std::isnan(a)&&std::isnan(b))||memcmp(&a,&b,4)==0;}
struct Projection{long double power,condition;int rank;};
// Independent unrotated 2-column least-squares projector. No source tau or
// source FP32 sums reused. This is validation only, never production.
static Projection projector(const float* x,const float* y,unsigned n,float freq,float scale){
  long double C=0,S=0,D=0,U=0,V=0;
  for(unsigned j=0;j<n;++j){long double phase=static_cast<long double>(freq)*x[j];long double c=cosl(phase),s=sinl(phase);C+=c*c;S+=s*s;D+=c*s;U+=y[j]*c;V+=y[j]*s;}
  long double det=C*S-D*D,trace=C+S;
  if(trace==0)return {0,INFINITY,0};
  if(det<=1e-14L*trace*trace)return {0.5L*scale*(U*U+V*V)/trace,INFINITY,1};
  return {0.5L*scale*(S*U*U-2*D*U*V+C*V*V)/det,trace*trace/det,2};
}
static long double qr(const std::vector<float>& x,const std::vector<float>& y,float f,float scale){
  std::vector<long double> a(x.size()),b(x.size());long double norm=0;
  for(size_t j=0;j<x.size();++j){a[j]=cosl((long double)f*x[j]);b[j]=sinl((long double)f*x[j]);norm+=a[j]*a[j];}
  norm=sqrtl(norm);for(auto& v:a)v/=norm;
  long double ab=0;for(size_t j=0;j<a.size();++j)ab+=a[j]*b[j];
  long double bn=0;for(size_t j=0;j<a.size();++j){b[j]-=ab*a[j];bn+=b[j]*b[j];}bn=sqrtl(bn);
  long double ay=0,by=0;for(size_t j=0;j<a.size();++j){ay+=a[j]*y[j];by+=b[j]/bn*y[j];}
  return 0.5L*scale*(ay*ay+by*by);
}
static void fields(const State& a,const State& b){float aa[9],bb[9];memcpy(aa,&a,36);memcpy(bb,&b,36);for(int k=0;k<9;++k){need(same(aa[k],bb[k]),"actual9FP32fields differ literal original source");++source_fields;}}
static void work_receipt(const Work& w,Config c,uint64_t calls){uint64_t blocks=(uint64_t(c.nf)+255)/256*256;need(w.calls==calls&&w.blocks==calls*blocks&&w.lanes==calls*blocks*256&&w.active==calls*c.nf&&w.pairs==calls*c.nf*c.nx&&w.trig==calls*c.nf*(uint64_t(c.nx)+1),"all physical calls/CUDA overlaunch lanes/frequencies/sample-sincos stages");}
static void exercise(const std::vector<float>& x,const std::vector<float>& y,const std::vector<float>& f,float scale,bool singular=false){
  unsigned n=f.size();std::vector<float> actual(n+2,-123),ref(n),literal(n);std::vector<State> states(n),gold(n);source_original(x.size(),n,x.data(),y.data(),f.data(),ref.data(),scale);source_states(x.size(),n,x.data(),y.data(),f.data(),literal.data(),scale,gold.data());work=Work{};
  for(unsigned r=0;r<2;++r){lombscargle_kernel(x.size(),n,x.data(),y.data(),f.data(),actual.data()+1,scale,states.data());need(actual.front()==-123&&actual.back()==-123,"output guard/tail fixture");for(unsigned i=0;i<n;++i){fields(states[i],gold[i]);need(same(actual[i+1],ref[i])&&same(literal[i],ref[i]),"actual sourceCPU allpower outputs");Projection p=projector(x.data(),y.data(),x.size(),f[i],scale);if(!singular){need(p.rank==2,"fixture full-rank projector");need(std::isfinite(actual[i+1])&&actual[i+1]>=0,"finite nonnegative source power");need(fabsl(actual[i+1]-p.power)<=1e-1L,"source vs independent LS projector originalepsilon");long double q=qr(x,y,f[i],scale);need(fabsl(q-p.power)<=1e-12L*std::max(1.L,fabsl(q)),"independent projector vs Gram-Schmidt geometry");}else{need(p.rank==1&&std::isfinite(p.power),"rank1 mathematical projector remains defined");need(std::isnan(actual[i+1]),"source singularNaN retained/not textbook corrected");}++math_fields;}}
  work_receipt(work,{uint32_t(x.size()),n,2,scale},2);
}
static void fixtures(){
  const float scale=2.f/1.5f;
  for(unsigned n:{3u,17u,63u}){
    std::vector<float> x(n),y(n);for(unsigned j=0;j<n;++j){x[j]=0.13f+j*.17f+(j%3)*.021f;y[j]=1.5f*cosf(1.3f*x[j])+2*sinf(1.3f*x[j]);}
    std::vector<float> f={.07f,.3f,1.3f,2.7f,7.f,-1.3f};exercise(x,y,f,scale);
    auto shifted=x;for(auto& v:shifted)v+=.25f;exercise(shifted,y,f,scale);
    for(float freq:f){auto a=projector(x.data(),y.data(),n,freq,scale),b=projector(shifted.data(),y.data(),n,freq,scale);need(fabsl(a.power-b.power)<=1e-4L,"time-shift invariance of two-column span");}
    long double energy=0;for(float v:y)energy+=(long double)v*v;auto peak=projector(x.data(),y.data(),n,1.3f,scale);need(fabsl(peak.power-0.5L*scale*energy)<1e-8L*std::max(1.L,energy),"known sinusoid projection recovers full signal energy");
    auto scaled=y;for(auto& v:scaled)v*=3;exercise(x,scaled,f,scale);for(float freq:f){auto a=projector(x.data(),y.data(),n,freq,scale),b=projector(x.data(),scaled.data(),n,freq,scale);need(fabsl(b.power-9*a.power)<1e-4L,"quadratic signal scaling/source constant multiplier");}
    std::fill(y.begin(),y.end(),0);exercise(x,y,f,scale);std::fill(y.begin(),y.end(),1);exercise(x,y,f,scale);need(projector(x.data(),y.data(),n,.07f,scale).power>0,"source is uncentered: constant signal need not vanish");
  }
  std::vector<float> x(17,0),y(17,1);exercise(x,y,{0.f,1.f,-1.f},scale,true);
  std::vector<float> x2(7),y2(7);for(unsigned i=0;i<7;++i){x2[i]=i*.31f;y2[i]=i%3-1.f;}std::vector<float> tail(257);for(unsigned i=0;i<tail.size();++i)tail[i]=.1f+i*.02f;exercise(x2,y2,tail,scale);
  float a[]={1},b[]={1};need(native_verify(a,b,1),"native equality");b[0]=1.1001f;need(!native_verify(a,b,1),"native originalabs1e-1 rejection");b[0]=NAN;need(!native_verify(a,b,1),"nonfinite native verifier must not silentlyPASS");
  fprintf(stderr,"BOUNDED source/LS/QR/sinusoid/time-shift/scaling/uncentered/zero-frequency/rank/tails/work/native fixtures PASS\n");
}
static void get(FILE* f,void* p,size_t n){if(fread(p,1,n,f)!=n)throw std::runtime_error("short complete oracle/capture");}
static void put(FILE* f,const void* p,size_t n){if(fwrite(p,1,n,f)!=n)throw std::runtime_error("oracle write failed");}
static void prepare(const char* path){Config c={1000,100000,100,2.f/1.5f};std::vector<float> x(c.nx),y(c.nx),freq(c.nf),literal(c.nf),original(c.nf);std::vector<State> states(c.nf);source_inputs(c,x.data(),y.data(),freq.data());fprintf(stderr,"PREP actual read-only OMP CPU helper ALL100000frequencies/1000samples\n");source_original(c.nx,c.nf,x.data(),y.data(),freq.data(),original.data(),c.y_dot);source_states(c.nx,c.nf,x.data(),y.data(),freq.data(),literal.data(),c.y_dot,states.data());OracleStats stats;long double energy=0;for(float v:y)energy+=(long double)v*v;
  for(unsigned i=0;i<c.nf;++i){need(same(literal[i],original[i])&&same(states[i].value,original[i]),"literal state oracle vs ACTUAL sourceCPU alloutputs");source_fields+=9;Projection p=projector(x.data(),y.data(),c.nx,freq[i],c.y_dot);need(p.rank==2&&std::isfinite(original[i])&&original[i]>=0,"full source fullrank finite nonnegative power");need(p.power>=-1e-12L&&p.power<=.5L*c.y_dot*energy+1e-9L,"allprojectors obey signal energy bound");double error=double(fabsl(original[i]-p.power));stats.max_math=std::max(stats.max_math,error);stats.max_condition=std::max(stats.max_condition,double(p.condition));need(error<=1e-1,"EVERY source power vs independent LD projector originalabsoluteepsilon");++math_fields;if((i+1)%10000==0)fprintf(stderr,"PREP independent allfreq%u/%u source/maxabs=%.12g PASS\n",i+1,c.nf,stats.max_math);}
  stats.frequencies=c.nf;stats.pairs=uint64_t(c.nx)*c.nf;FILE* f=fopen(path,"wbx");if(!f)throw std::runtime_error("oracle path must be new");Header h={0x4c534f31,1,c};put(f,&h,sizeof(h));put(f,x.data(),size_t(c.nx)*4);put(f,y.data(),size_t(c.nx)*4);put(f,freq.data(),size_t(c.nf)*4);put(f,states.data(),size_t(c.nf)*sizeof(State));put(f,original.data(),size_t(c.nf)*4);put(f,&stats,sizeof(stats));if(fclose(f))throw std::runtime_error("oracle close failed");fprintf(stderr,"FULL SOURCE/INDEPENDENT PROJECTOR PREP PASS max_abs=%.12g max_trace2_over_det=%.12g angular-frequency/uncentered/source_scale=%.9g\n",stats.max_math,stats.max_condition,c.y_dot);
}
static void artifact(const char* path,const char* oracle_path,bool standard){FILE* o=fopen(oracle_path,"rb");if(!o)throw std::runtime_error("oracle open failed");Header oh;get(o,&oh,sizeof(oh));need(oh.magic==0x4c534f31&&oh.version==1,"oracle format");Config c=oh.config;size_t count=size_t(c.nx)*2+c.nf;std::vector<float> inputs(count),cpu(c.nf),independent_inputs(count);std::vector<State> expected(c.nf),actual(c.nf);OracleStats stats;get(o,inputs.data(),count*4);get(o,expected.data(),size_t(c.nf)*sizeof(State));get(o,cpu.data(),size_t(c.nf)*4);get(o,&stats,sizeof(stats));need(fgetc(o)==EOF,"oracle trailing bytes");fclose(o);need(stats.frequencies==c.nf&&stats.pairs==uint64_t(c.nx)*c.nf&&stats.max_math<=1e-1,"full independent source/projector oracle receipt");source_inputs(c,independent_inputs.data(),independent_inputs.data()+c.nx,independent_inputs.data()+2*c.nx);need(!memcmp(inputs.data(),independent_inputs.data(),count*4),"ALL actual source input grids/signal regenerated");
  FILE* f=fopen(path,"rb");if(!f)throw std::runtime_error("capture open failed");Header h;get(f,&h,sizeof(h));need(h.magic==0x4c534331&&h.version==1&&h.config.nx==c.nx&&h.config.nf==c.nf&&h.config.y_dot==c.y_dot,"actual source capture configuration");c.repeat=h.config.repeat;if(standard)need(c.nx==1000&&c.nf==100000&&c.repeat==100,"original standard fullshape100repetitions");get(f,independent_inputs.data(),count*4);need(!memcmp(inputs.data(),independent_inputs.data(),count*4),"EVERY actual input vs prevalidatedsource/mathinput");Work w;
  for(unsigned r=0;r<c.repeat;++r){uint32_t iteration;get(f,&iteration,4);get(f,&w,sizeof(w));need(iteration==r,"physical call ordering");work_receipt(w,c,r+1);get(f,actual.data(),size_t(c.nf)*sizeof(State));for(unsigned i=0;i<c.nf;++i)fields(actual[i],expected[i]);if((r+1)%10==0||r==0)fprintf(stderr,"FULL ACTUAL call%u/%u ALL9fields/frequency=%u source+math PASS\n",r+1,c.repeat,c.nf);}
  uint32_t error;get(f,&error,4);std::vector<float> final_cpu(c.nf);get(f,final_cpu.data(),size_t(c.nf)*4);Work final;uint64_t compared;get(f,&final,sizeof(final));get(f,&compared,8);need(!memcmp(&w,&final,sizeof(w))&&compared==uint64_t(c.repeat)*c.nf*9,"all observer/work final receipts");need(!memcmp(cpu.data(),final_cpu.data(),size_t(c.nf)*4)&&error==0,"ALL actual native CPU outputs/originalabsoluteEPS PASS");need(fgetc(f)==EOF,"capture EOF/all outputs accounted");fclose(f);math_fields+=c.nf;fprintf(stderr,"FULL ACTUAL SOURCE/INDEPENDENT PASS calls=%u frequencies_per_call=%u all_state_fields=%llu actual_pairs=%llu source_vs_LD_projector_max_abs=%.12g original_abs_epsilon=0.1\n",c.repeat,c.nf,(unsigned long long)compared,(unsigned long long)final.pairs,stats.max_math);
}
int main(int argc,char** argv){try{if(argc==1)fixtures();else if(argc==3&&!strcmp(argv[1],"--prepare"))prepare(argv[2]);else if(argc==4&&(!strcmp(argv[1],"--artifact")||!strcmp(argv[1],"--standard")))artifact(argv[2],argv[3],!strcmp(argv[1],"--standard"));else throw std::runtime_error("usage: check [--prepare new-oracle | --standard capture oracle]");fprintf(stderr,"Lombscargle gates PASS assertions=%llu source_fields=%llu independent_math_fields=%llu\n",(unsigned long long)assertions,(unsigned long long)source_fields,(unsigned long long)math_fields);return 0;}catch(const std::exception& e){fprintf(stderr,"Lombscargle check FAIL: %s assertions=%llu\n",e.what(),(unsigned long long)assertions);return 1;}}
