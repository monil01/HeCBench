// Test-only independent probability/digamma math and original-source control.
// No production state is supplied by any oracle. Original source license LICENSE.
#include "kernel.h"
#include "source_cpu.h"
#include <vector>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <algorithm>

static uint64_t checks=0,math_failures=0;
static long double worst=0,worst_scaled=0;
static void require(bool ok,const char *why){++checks;if(!ok)throw std::runtime_error(why);}
static void near(long double a,long double b,const char *why){
  ++checks;long double e=fabsl(a-b),scaled=e/fmaxl(1,fabsl(b));worst=fmaxl(worst,e);worst_scaled=fmaxl(worst_scaled,scaled);
  if(!std::isfinite(a)||!std::isfinite(b)||scaled>1e-3L){if(math_failures<8)fprintf(stderr,"MATH FAIL %s %.15Lg %.15Lg scaled=%.12Lg\n",why,a,b,scaled);++math_failures;}
}
static void same(const std::vector<float>&a,const std::vector<float>&b,const char *why){
  require(a.size()==b.size(),"field size");for(size_t i=0;i<a.size();++i)require(std::isfinite(a[i])&&std::isfinite(b[i])&&!memcmp(&a[i],&b[i],4),why);
}
struct State {
  int teams,lanes,topics,words,rows,iters;unsigned rng_calls=0;
  std::vector<float> alpha,beta,gamma,grad,nb,train,val,counts;
  std::vector<int> cols,indptr,locks;
  std::vector<unsigned char> mask;
  State(int k,int w,int r,int t,int l,int it):teams(t),lanes(l),topics(k),words(w),rows(r),iters(it),alpha(k,1),beta(size_t(w)*k,1),gamma(size_t(r)*k),grad(size_t(t)*k),nb(size_t(w)*k),train(t),val(t),counts(w,.5f),cols(w),indptr(r+1),locks(w),mask(w){for(int i=0;i<w;++i)cols[i]=i;}
};
static void call(State&s,bool init,bool source){
  bool *mask=new bool[s.words];for(int i=0;i<s.words;++i)mask[i]=s.mask[i]!=0;
  try{
    if(source)SourceEstep(s.teams,s.lanes,4*s.topics,s.cols.data(),s.indptr.data(),mask,s.counts.data(),init,s.words,s.rows,s.topics,s.iters,s.alpha.data(),s.beta.data(),s.gamma.data(),s.grad.data(),s.nb.data(),s.train.data(),s.val.data(),s.locks.data());
    else EstepKernel(s.teams,s.lanes,4*s.topics,s.cols.data(),s.indptr.data(),mask,s.counts.data(),init,s.words,s.rows,s.topics,s.iters,s.alpha.data(),s.beta.data(),s.gamma.data(),s.grad.data(),s.nb.data(),s.train.data(),s.val.data(),s.locks.data());
  }catch(...){delete[]mask;throw;}delete[]mask;
}
static void compare(const State&a,const State&b){
  same(a.alpha,b.alpha,"alpha source exact");same(a.beta,b.beta,"beta source exact");same(a.gamma,b.gamma,"gamma source exact");same(a.grad,b.grad,"gradient source exact");same(a.nb,b.nb,"newbeta source exact");same(a.train,b.train,"train source exact");same(a.val,b.val,"validation source exact");same(a.counts,b.counts,"counts source exact");
  require(a.cols==b.cols&&a.indptr==b.indptr&&a.mask==b.mask&&a.locks==b.locks,"integer/mask source exact");
  for(int v:a.locks)require(v==0,"all locks released");
}
// Independent digamma: recurrence to32, then ordinary Bernoulli expansion at x
// (not source's shifted7 polynomial). Coefficients B2..B12, long-double test only.
static long double psi(long double x){
  long double shift=0;while(x<32){shift-=1/x;x+=1;}
  long double q=1/(x*x);
  return shift+logl(x)-1/(2*x)-q*(1.L/12-q*(1.L/120-q*(1.L/252-q*(1.L/240-q*(1.L/132-q*691.L/32760)))));
}
struct Ideal {
  std::vector<long double> gamma,grad,nb,train,val;
  explicit Ideal(const State&s):gamma(s.gamma.begin(),s.gamma.end()),grad(s.grad.begin(),s.grad.end()),nb(s.nb.begin(),s.nb.end()),train(s.train.begin(),s.train.end()),val(s.val.begin(),s.val.end()){}
};
static void ideal_step(const State&s,Ideal&o,bool init){
  const int n=s.topics;std::vector<long double> ng(n),vphi(n),phi(n),weights(n);
  for(int team=0;team<s.teams;++team)for(int row=team;row<s.rows;row+=s.teams){
    int begin=s.indptr[row],end=s.indptr[row+1];size_t base=size_t(row)*n;
    if(init)for(int j=0;j<n;++j)o.gamma[base+j]=s.alpha[j]+(end-begin)/n;
    std::fill(vphi.begin(),vphi.end(),0);
    for(int iter=0;iter<s.iters;++iter){
      std::fill(ng.begin(),ng.end(),0);
      // Test-only reuse of invariant mathematical weights; production recomputes
      // source Digamma/exp for every word/lane/iteration with no cache.
      for(int j=0;j<n;++j)weights[j]=expl(psi(o.gamma[base+j]));
      for(int word=begin;word<end;++word){int w=s.cols[word];long double c=s.counts[word];bool validation=s.mask[word]!=0;
        if(!validation||iter+1==s.iters){
          long double sum=0;for(int j=0;j<n;++j){phi[j]=s.beta[size_t(w)*n+j]*weights[j];sum+=phi[j];}
          require(sum>0&&std::isfinite(sum),"independent positive probability denominator");
          long double norm=0;for(int j=0;j<n;++j){phi[j]/=sum;norm+=phi[j];if(validation)vphi[j]+=c*phi[j];else ng[j]+=c*phi[j];}
          require(fabsl(norm-1)<1e-12L,"independent normalized probability");
        }
        if(iter+1==s.iters){long double loss=0;
          for(int j=0;j<n;++j){if(!validation)o.nb[size_t(w)*n+j]+=c*phi[j];loss+=phi[j]*(logl(fmaxl(s.beta[size_t(w)*n+j],(long double)EPS))-logl(fmaxl(phi[j],(long double)EPS)));}
          if(validation)o.val[team]+=c*loss;else o.train[team]+=c*loss;
        }
      }
      for(int j=0;j<n;++j)o.gamma[base+j]=s.alpha[j]+ng[j];
    }
    long double sum=0;for(int j=0;j<n;++j)sum+=o.gamma[base+j];
    long double psi_sum=psi(sum);
    for(int j=0;j<n;++j){long double expectation=psi(o.gamma[base+j])-psi_sum;o.grad[size_t(team)*n+j]+=expectation;o.train[team]+=ng[j]*expectation;o.val[team]+=vphi[j]*expectation;}
  }
}
static void compare_math(const State&s,const Ideal&m){
  for(size_t i=0;i<s.gamma.size();++i)near(s.gamma[i],m.gamma[i],"gamma ideal");
  for(size_t i=0;i<s.grad.size();++i)near(s.grad[i],m.grad[i],"gradient ideal");
  for(size_t i=0;i<s.nb.size();++i)near(s.nb[i],m.nb[i],"newbeta ideal");
  for(size_t i=0;i<s.train.size();++i){near(s.train[i],m.train[i],"train partial ELBO ideal");near(s.val[i],m.val[i],"validation partial ELBO ideal");}
}
static void exercise(State s){State ref=s;Ideal ideal(s);
  for(int pass=0;pass<3;++pass){bool init=pass==0;call(s,init,false);call(ref,init,true);ideal_step(s,ideal,init);compare(s,ref);compare_math(s,ideal);}
}
static void fixtures(){
  float rounding[3]={16777216.f,1.f,-16777216.f};require(ReduceSum(rounding,3)==0,"source FP32 leftfold nonassociativity (not warp/double)");
  const long double euler=.577215664901532860606512090082402431L;
  require(fabsl(psi(1)+euler)<1e-17L,"independent psi1=-Euler gamma");
  for(float x:{.001f,.125f,.5f,1.f,2.f,6.99f,7.f,32.f,500.f})near(Digamma(x),psi(x),"source Digamma approximation versus independent math");
  for(int k:{1,2,7,33,1000})for(int lanes:{1,7,32,256})for(int iter:{1,2,7}){
    State s(k,9,5,3,lanes,iter);s.indptr={0,2,2,5,8,9};
    for(int j=0;j<k;++j)s.alpha[j]=.5f+float(j%7)*.25f;
    for(size_t j=0;j<s.beta.size();++j)s.beta[j]=float((j*17+3)%41+1)/41.f;
    for(int j=0;j<9;++j){s.cols[j]=j%4;s.counts[j]=j%4==0?0.f:.5f;s.mask[j]=(j%3==0);}
    exercise(s);
  }
  for(int iter:{1,2,64})for(int validation:{0,1}){
    State one(1,4,1,2,7,iter);one.indptr={0,4};one.beta={.25f,.5f,.75f,1.f};std::fill(one.mask.begin(),one.mask.end(),validation);
    State ref=one;call(one,true,false);call(ref,true,true);compare(one,ref);
    near(one.gamma[0],validation?1:3,"single-topic exact gamma");near(one.grad[0],0,"single-topic exact gradient");
    long double loss=.5L*(logl(.25L)+logl(.5L)+logl(.75L));near(validation?one.val[0]:one.train[0],loss,"single-topic closedform weighted logbeta");
    State uniform(4,4,1,1,7,iter);uniform.indptr={0,4};uniform.counts.assign(4,1.f);std::fill(uniform.mask.begin(),uniform.mask.end(),validation);
    exercise(uniform);
  }
  State eps(7,3,2,1,32,64);eps.indptr={0,0,3};eps.beta[0]=0;eps.beta[1]=1e-10f;eps.beta[2]=1e-6f;eps.mask[0]=1;exercise(eps);
  State integers(3,2,1,1,7,1);integers.indptr={0,2};integers.alpha={.125f,.5f,2.f};integers.beta={.1f,.7f,.2f,.3f,.2f,.5f};exercise(integers);
  State known(3,1,1,1,7,1);known.indptr={0,1};known.alpha={1,2,3};
  State kr=known;call(known,true,false);call(kr,true,true);compare(known,kr);
  long double harmonic_weights[3]={1,expl(1.L),expl(1.5L)},den=1+expl(1.L)+expl(1.5L);
  for(int j=0;j<3;++j){near(known.gamma[j],j+1+.5L*harmonic_weights[j]/den,"integer-init harmonic digamma closed posterior");near(known.nb[j],.5L*harmonic_weights[j]/den,"closed posterior probability counts");}
  State symmetric(4,4,1,1,7,1);symmetric.indptr={0,4};symmetric.counts.assign(4,1.f);
  call(symmetric,true,false);long double elog=1;for(int j=1;j<=7;++j)elog-=1.L/j;
  for(int j=0;j<4;++j){near(symmetric.gamma[j],2,"uniform posterior gamma2");near(symmetric.grad[j],elog,"uniform gradient harmonic psi2-psi8");}
  for(float v:symmetric.nb)require(v==.25f,"uniform normalized topic count exactlyquarter");
  near(symmetric.train[0],4*(logl(4.L)+elog),"uniform partialELBO closed logarithm/harmonic value");
  for(int bad=0;bad<5;++bad){bool caught=false;float f=1;int idx[2]={0,0},lock=0;bool mask=false;
    try{EstepKernel(bad==0?0:1,bad==1?0:1,bad==2?0:4,idx,idx,&mask,&f,true,1,1,bad==3?0:1,bad==4?0:1,&f,&f,&f,&f,&f,&f,&f,&lock);}catch(const std::invalid_argument&){caught=true;}require(caught,"invalid geometry rejects");}
  State zero(2,1,1,1,7,1);zero.indptr={0,1};zero.beta.assign(2,0);bool caught=false;try{call(zero,true,false);}catch(const std::runtime_error&){caught=true;}require(caught,"zero probability denominator rejects, not NaN PASS");
  printf("PASS bounded source/digamma/probability/closedform/stage/emptyrow/gridstride/duplicateword/tail fixtures checks=%llu\n",(unsigned long long)checks);fflush(stdout);
}
// Independent glibc additive31/lag3 generator with Park-Miller initialization;
// unsigned64 modular arithmetic, no production rand calls in expected stream.
struct GlibcRandom {
  uint32_t ring[31];uint64_t index=344;
  explicit GlibcRandom(uint32_t seed){uint32_t r[344];r[0]=seed;for(int i=1;i<31;++i)r[i]=uint64_t(16807)*r[i-1]%2147483647;
    for(int i=31;i<34;++i)r[i]=r[i-31];
    for(int i=34;i<344;++i)r[i]=uint64_t(r[i-31])+r[i-3];
    for(int i=313;i<344;++i)ring[i%31]=r[i];}
  uint32_t word(){uint32_t v=uint64_t(ring[index%31])+ring[(index-3)%31];ring[index%31]=v;++index;return v>>1;}
};
static State original_input(){
  require(RAND_MAX==2147483647,"current glibc rand source platform contract");State s(1000,10266,500,500,256,64);GlibcRandom math(123);srand(123);
  for(float &x:s.alpha){int actual=rand();require(uint32_t(actual)==math.word(),"every actual alpha RNG word");x=(float)actual/(float)RAND_MAX;++s.rng_calls;}
  for(float &x:s.beta){int actual=rand();require(uint32_t(actual)==math.word(),"every actual beta RNG word");x=(float)actual/(float)RAND_MAX;++s.rng_calls;}
  s.indptr[500]=10265;
  for(int i=500;i>=1;--i){int actual=rand();require(uint32_t(actual)==math.word(),"every actual CSR RNG word");++s.rng_calls;int t=s.indptr[i]-1-actual%20;if(t<0)break;s.indptr[i-1]=t;}
  printf("PASS independent complete RNG stream draws=%u CSRfirst=%d last=%d activecolumns=%d\n",s.rng_calls,s.indptr.front(),s.indptr.back(),s.indptr.back()-s.indptr.front());fflush(stdout);return s;
}
static void full_shape(){
  State s=original_input(),ref=s;Ideal ideal(s);
  puts("Full original shape: ONE bounded training call, not native100");fflush(stdout);
  call(s,true,false);call(ref,true,true);compare(s,ref);ideal_step(s,ideal,true);compare_math(s,ideal);
  puts("PASS full shape training all actual persistent float fields/source/math");fflush(stdout);
  std::fill(s.mask.begin(),s.mask.end(),1);ref.mask=s.mask;
  call(s,false,false);call(ref,false,true);compare(s,ref);ideal_step(s,ideal,false);compare_math(s,ideal);
  puts("PASS full shape validation all actual persistent float fields/source/math");
}
static void san_shape(){
  State s(1000,10266,500,500,256,1);
  for(int i=0;i<=500;++i)s.indptr[i]=i;
  s.cols[499]=10265; // Last physical beta/newbeta row and last gamma/gradient team.
  for(int i=0;i<500;++i)s.mask[i]=i%2;
  exercise(s);puts("PASS SAN allocation/index-boundary fixture full1000/10266/500/256 arrays, 1inneriteration, NOT native100");
}
static void bytes(FILE*f,void*p,size_t n){require(fread(p,1,n,f)==n,"snapshot exact read");}
static State read_state(const char*prefix,unsigned phase,unsigned &repeat){
  std::string path=std::string(prefix)+"."+std::to_string(phase)+".state";FILE*f=fopen(path.c_str(),"rb");require(f!=nullptr,"open actual native state");
  uint64_t h[12];bytes(f,h,sizeof(h));
  require(h[0]==phase&&h[1]==100&&h[2]==123&&h[4]==500&&h[5]==256&&h[6]==1000&&h[7]==10266&&h[8]==500&&h[9]==64&&h[10]==4&&h[11]==4,"original native100 exact dimensions/header");
  repeat=h[1];State s(1000,10266,500,500,256,64);s.rng_calls=h[3];
  bytes(f,s.alpha.data(),s.alpha.size()*4);bytes(f,s.beta.data(),s.beta.size()*4);bytes(f,s.gamma.data(),s.gamma.size()*4);bytes(f,s.grad.data(),s.grad.size()*4);bytes(f,s.nb.data(),s.nb.size()*4);bytes(f,s.train.data(),s.train.size()*4);bytes(f,s.val.data(),s.val.size()*4);bytes(f,s.counts.data(),s.counts.size()*4);bytes(f,s.cols.data(),s.cols.size()*4);bytes(f,s.indptr.data(),s.indptr.size()*4);bytes(f,s.locks.data(),s.locks.size()*4);bytes(f,s.mask.data(),s.mask.size());
  require(fgetc(f)==EOF&&!ferror(f),"no omitted/extra snapshot fields");require(fclose(f)==0,"snapshot close");return s;
}
static void check_full(const char*prefix){
  unsigned repeat=0;State start=read_state(prefix,0,repeat),training=read_state(prefix,1,repeat),validation=read_state(prefix,2,repeat),input=original_input();compare(start,input);
  require(start.rng_calls==input.rng_calls&&training.rng_calls==input.rng_calls&&validation.rng_calls==input.rng_calls,"actual initialized RNG draw count unchanged");
  same(start.alpha,training.alpha,"actual immutable alpha training");same(start.alpha,validation.alpha,"actual immutable alpha validation");same(start.beta,training.beta,"actual immutable beta training");same(start.beta,validation.beta,"actual immutable beta validation");same(training.nb,validation.nb,"validation leaves newbeta BITWISE unchanged");same(training.train,validation.train,"validation leaves training losses BITWISE unchanged");
  long double asum=0;for(float a:start.alpha)asum+=a;long double psi_asum=psi(asum);
  std::vector<long double> expected_mass(start.words),weights(start.topics),elog(start.topics);
  for(int j=0;j<start.topics;++j){elog[j]=psi(start.alpha[j])-psi_asum;weights[j]=expl(psi(start.alpha[j]));}
  for(int team=0;team<start.teams;++team){
    require(training.val[team]==0,"all-training phase no validation loss");
    long double gamma_mass=0,counts_mass=0,expected_validation=0;
    for(int row=team;row<start.rows;row+=start.teams){
      for(int k=start.indptr[row];k<start.indptr[row+1];++k){int word=start.cols[k];long double count=start.counts[k];counts_mass+=count;expected_mass[word]+=count*repeat;
        long double sum=0;for(int j=0;j<start.topics;++j)sum+=start.beta[size_t(word)*start.topics+j]*weights[j];
        require(sum>0,"actual full validation denominator positive");
        for(int j=0;j<start.topics;++j){long double probability=start.beta[size_t(word)*start.topics+j]*weights[j]/sum;
          expected_validation+=count*probability*(logl(fmaxl(start.beta[size_t(word)*start.topics+j],(long double)EPS))-logl(fmaxl(probability,(long double)EPS))+elog[j]);
        }
      }
      for(int j=0;j<start.topics;++j){size_t index=size_t(row)*start.topics+j;gamma_mass+=training.gamma[index];require(std::isfinite(training.gamma[index])&&training.gamma[index]>=start.alpha[j],"training posterior lower bound");require(validation.gamma[index]==start.alpha[j],"full validation posterior exactly alpha");}
    }
    near(gamma_mass,asum+counts_mass,"actual training posterior conserved probability mass");
    near(validation.val[team],repeat*expected_validation,"full100 validation loss independent closed mathematical expression");
    for(int j=0;j<start.topics;++j){size_t index=size_t(team)*start.topics+j;near((long double)validation.grad[index]-training.grad[index],repeat*elog[j],"actual cumulative validation gradient increment");require(std::isfinite(training.grad[index])&&training.grad[index]<=0,"training cumulative expectation sign/finite");}
  }
  for(int word=0;word<start.words;++word){long double mass=0;
    require(training.mask[word]==0&&validation.mask[word]==1&&training.locks[word]==0&&validation.locks[word]==0,"actual phase flags and released locks");
    require(training.cols[word]==start.cols[word]&&validation.cols[word]==start.cols[word],"actual immutable columns");
    require(training.counts[word]==start.counts[word]&&validation.counts[word]==start.counts[word],"actual immutable counts");
    for(int j=0;j<start.topics;++j){float v=training.nb[size_t(word)*start.topics+j];require(std::isfinite(v)&&v>=0,"every accumulated probability nonnegative");mass+=v;}
    near(mass,expected_mass[word],"full100 beta sufficient-statistic count conservation incl unused prefix/suffix");
  }
  require(training.indptr==start.indptr&&validation.indptr==start.indptr,"actual immutable CSR");
  puts("PASS all actual full100 initialization/RNG, training conservation, validation closed-form gamma/gradient/loss and immutable fields");
  puts("LIMIT: complete training history equality supplied separately by full source CPU replay; independent full100 checks are invariants/closed validation, not an independent full training-history replay");
}
int main(int argc,char **argv)try{
  fixtures();if(argc==2&&!strcmp(argv[1],"--full-shape"))full_shape();
  else if(argc==2&&!strcmp(argv[1],"--san-shape"))san_shape();
  else if(argc==2&&!strcmp(argv[1],"--rng")){State input=original_input();(void)input;}
  else if(argc==3&&!strcmp(argv[1],"--check-full"))check_full(argv[2]);
  else if(argc!=1)throw std::runtime_error("Usage: accuracy [--full-shape | --san-shape | --rng | --check-full prefix]");
  printf("%s checks=%llu math_failures=%llu worst_abs=%.12Lg worst_scaled=%.12Lg fixed_bound=1e-3*max(1,abs(math))\n",math_failures?"FAIL":"PASS",(unsigned long long)checks,(unsigned long long)math_failures,worst,worst_scaled);return math_failures?1:0;
}catch(const std::exception&e){fprintf(stderr,"FAIL accuracy: %s\n",e.what());return 1;}
