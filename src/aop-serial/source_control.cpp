// Validation only. Actual input replay, original-CUDA arithmetic and all fields.
// No production kernel/helper is included or called.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <random>
#include <string>
#include <cstdint>
#include <cassert>
struct double4 {double x,y,z,w;};
#include "source_math.h"
static double payoff(double s,double strike,bool put){return std::fmax(put?strike-s:s-strike,0.0);}
static bool eligible(double s,double strike,bool put){return put?s<strike:s>strike;}
static uint64_t checks=0;
static void need(bool condition,const char*name){++checks;if(!condition){fprintf(stderr,"FAIL %s at check%llu\n",name,(unsigned long long)checks);exit(1);}}
static void one(const std::string&prefix,int run,int runs,std::default_random_engine&rng,std::normal_distribution<double>&normal,std::vector<double>&expected_svd){
  std::string path=prefix+"."+std::to_string(run)+".bin";FILE*f=fopen(path.c_str(),"rb");if(!f){perror(path.c_str());exit(1);}
  uint32_t h[8];need(fread(h,sizeof(h),1,f)==1,"actual header");
  need(h[0]==0x414f5031u&&h[1]==uint32_t(run)&&h[2]==uint32_t(runs),"complete actual run sequence");
  const int steps=h[3],paths=h[4];const bool put=h[5];const int slots=h[6];
#ifdef WITH_FULL_W_MATRIX
  need(slots==15,"source full W build");
#else
  need(slots==12,"source compact W build");
#endif
  need(steps>0&&paths>0&&uint64_t(steps)*paths<=INT32_MAX,"source shape");
  double param[7],price;need(fread(param,sizeof(param),1,f)==1&&fread(&price,sizeof(price),1,f)==1,"actual parameters/price");
  const double T=param[0],S0=param[1],K=param[2],rate=param[3],sigma=param[4],dt=param[5];
  need(dt==T/steps&&std::isfinite(price),"source dt/finite price");
  size_t cells=size_t(steps)*paths;std::vector<double>samples(cells),actual(cells),svd(16*steps);std::vector<int>flags(steps),expected_flags(steps,0);
  need(fread(samples.data(),sizeof(double),cells,f)==cells&&fread(actual.data(),sizeof(double),cells,f)==cells&&fread(svd.data(),sizeof(double),16*steps,f)==size_t(16*steps)&&fread(flags.data(),sizeof(int),steps,f)==size_t(steps)&&fgetc(f)==EOF,"all actual array bytes");fclose(f);
  for(double sample:samples){double expected=normal(rng);need(memcmp(&sample,&expected,sizeof(sample))==0,"all continuous original RNG variates");}
  std::vector<double>expected(cells);
  for(int p=0;p<paths;++p){
    const double drift=(rate-.5*sigma*sigma)*dt,sigma_dt=sigma*sqrt(dt);double S=S0;
    for(int t=0;t<steps;++t){int i=t*paths+p;S=S*exp(drift+sigma_dt*samples[i]);expected[i]=t==steps-1?payoff(S,K,put):S;}
  }
  if(run==0)expected_svd.assign(16*steps,0.0);
  need(expected_svd.size()==size_t(16*steps),"fixed original dimensions");
  for(int t=0;t<steps-1;++t){
    // Independent source scheduling: visit each lane's entire stride stream,
    // not production's cooperative round/prefix phases. First3 are determined
    // directly by global input order. Same canonical final atomic lane order.
    double first[3]={};int first_count=0,count=0;double4 lane[256]={};
    for(int p=0;p<paths;++p)if(eligible(expected[t*paths+p],K,put)&&first_count<3)first[first_count++]=expected[t*paths+p];
    for(int lid=0;lid<256;++lid)for(int p=lid;p<paths;p+=256){
      double S=expected[t*paths+p],x=0,x2=0;
      if(eligible(S,K,put)){++count;x=S;x2=x*x;}
      lane[lid].x+=x;lane[lid].y+=x2;lane[lid].z+=x2*x;lane[lid].w+=x2*x2;
    }
    if(count<4){expected_flags[t]=1;continue;}
    double4 total={0,0,0,0};for(int lid=0;lid<256;++lid){total.x+=lane[lid].x;total.y+=lane[lid].y;total.z+=lane[lid].z;total.w+=lane[lid].w;}
    double matrix[15]={};std::copy(first,first+3,matrix);source_core::svd_3x3(count,total,matrix);
    std::copy(matrix,matrix+slots,expected_svd.begin()+16*t);
  }
  need(memcmp(svd.data(),expected_svd.data(),svd.size()*sizeof(double))==0,"all original-CUDA-source SVD fields and defined diagnostic storage");
  need(flags==expected_flags,"all complete source skip flags");
  double*cash=expected.data()+size_t(steps-1)*paths;const double discount=std::exp(-rate*dt);
  for(int t=steps-2;t>=0;--t){
    double beta[3]={};const double*R=expected_svd.data()+16*t;
    if(!expected_flags[t]){
      double i00=R[0]!=0?1/R[0]:0,i11=R[3]!=0?1/R[3]:0,i22=R[5]!=0?1/R[5]:0;
      const double i01=i00*i11*R[1],i02=i00*i22*R[2],i12=i22*R[4];
      for(int p=0;p<paths;++p){
        double S=expected[t*paths+p],q1=i11*S-i01,q2=i22*S*S-i02-q1*i12;
#ifdef WITH_FULL_W_MATRIX
        double wi0=R[6]*i00+R[7]*q1+R[8]*q2,wi1=R[9]*i00+R[10]*q1+R[11]*q2,wi2=R[12]*i00+R[13]*q1+R[14]*q2;
#else
        double wi0=R[6]*i00+R[7]*q1+R[8]*q2,wi1=R[9]*q1+R[10]*q2,wi2=R[11]*q2;
#endif
        double y=eligible(S,K,put)?cash[p]:0;beta[0]+=wi0*y;beta[1]+=wi1*y;beta[2]+=wi2*y;
      }
    }
    for(int p=0;p<paths;++p){
      const double old=discount*cash[p];if(expected_flags[t]){cash[p]=old;continue;}
      double S=expected[t*paths+p],S2=S*S,exercise=payoff(S,K,put),continuation=beta[0]+beta[1]*S+beta[2]*S2;
      continuation*=discount;if(exercise<=1e-8||exercise<=continuation)exercise=old;cash[p]=exercise;
    }
  }
  double sum=0;for(int p=0;p<paths;++p)sum+=cash[p];double source_price=discount*sum/double(paths);
  for(size_t i=0;i<cells;++i)need(memcmp(&expected[i],&actual[i],sizeof(double))==0&&std::isfinite(actual[i]),"every actual path/final-cashflow source bit");
  need(memcmp(&source_price,&price,sizeof(double))==0,"actual final price exact source arithmetic");
  printf("PASS source run=%d/%d steps=%d paths=%d all=%zu path-cashflow fields/RNG/SVD/flags exact price=%.17g checks=%llu\n",run,runs,steps,paths,cells,price,(unsigned long long)checks);fflush(stdout);
}
int main(int argc,char**argv){
  if(argc!=3)return 2;
  int runs=atoi(argv[2]);if(runs<1)return 2;
  std::default_random_engine rng;std::normal_distribution<double>normal(0,1);std::vector<double>matrices;
  for(int run=0;run<runs;++run)one(argv[1],run,runs,rng,normal,matrices);
  printf("PASS all %d physical runs and %llu actual source/input checks\n",runs,(unsigned long long)checks);
}
