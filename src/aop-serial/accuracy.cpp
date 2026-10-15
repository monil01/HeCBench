// Test only: source moment publication plus independent polynomial/GBM/tree math.
#define AOP_PHASE_AUDIT
#define main aopProductionMain
#include "main.cpp"
#undef main
#include <vector>
#include <cassert>
#include <array>
struct Record {bool present=false;int count=0;double moment[4]={},first[3]={};};
static std::vector<Record> records;
static uint64_t checks=0;
void aopMomentAudit(int bid,int count,double4 total,const double*first){
  if(size_t(bid)>=records.size())records.resize(bid+1);
  Record&r=records[bid];r.present=true;r.count=count;
  r.moment[0]=total.x;r.moment[1]=total.y;r.moment[2]=total.z;r.moment[3]=total.w;
  std::copy(first,first+3,r.first);
}
static void moment_case(int n,bool call){
  const int teams=3;std::vector<double>paths(teams*n),svds(teams*16,0);
  int flags[teams]={};records.assign(teams,{});
  for(int t=0;t<teams;++t)for(int p=0;p<n;++p)paths[t*n+p]=(call?3.5:.5)+((p+3*t)%17)*.25;
  if(call)prepare_svd_kernel<256>(teams,n,4,PayoffCall(4),paths.data(),flags,svds.data());
  else prepare_svd_kernel<256>(teams,n,4,PayoffPut(4),paths.data(),flags,svds.data());
  for(int t=0;t<teams;++t){
    int m=0;std::vector<double>first;long double powers[5]={};
    for(int p=0;p<n;++p){double x=paths[t*n+p];if(!(call?x>4:x<4))continue;
      if(first.size()<3)first.push_back(x);
      ++m;
      long double value=1;for(int k=0;k<5;++k){powers[k]+=value;value*=x;}
    }
    assert(flags[t]==(m<4));++checks;
    if(m<4){assert(!records[t].present);continue;}
    assert(records[t].present&&records[t].count==m);
    for(int k=0;k<3;++k){assert(records[t].first[k]==first[k]);++checks;}
    for(int k=0;k<4;++k){assert(records[t].moment[k]==powers[k+1]);++checks;}
    double*R=svds.data()+16*t;
    long double matrix[3][3]={{R[0],R[1],R[2]},{0,R[3],R[4]},{0,0,R[5]}};
    for(int i=0;i<3;++i)for(int j=0;j<3;++j){long double sum=0;for(int k=0;k<3;++k)sum+=matrix[k][i]*matrix[k][j];
      assert(fabsl(sum-powers[i+j])<=1e-8L*fmaxl(1,fabsl(powers[i+j])));++checks;}
  }
}
static void regression(){
  const int n=512;std::vector<double>stock(n),cash(n),svds(16,0);
  for(int p=0;p<n;++p){stock[p]=.5+(p%13)*.25;cash[p]=1+.25*stock[p]+.125*stock[p]*stock[p];}
  int flag=0;prepare_svd_kernel<256>(1,n,4,PayoffPut(4),stock.data(),&flag,svds.data());assert(!flag);
  double beta[3]={17,18,19};
  for(int rep=0;rep<3;++rep){compute_beta_kernel<128>(n,PayoffPut(4),svds.data(),stock.data(),cash.data(),&flag,beta);
    assert(fabs(beta[0]-1)<1e-8&&fabs(beta[1]-.25)<1e-8&&fabs(beta[2]-.125)<1e-8);checks+=3;}
  flag=1;compute_beta_kernel<128>(n,PayoffPut(4),svds.data(),stock.data(),cash.data(),&flag,beta);
  assert(beta[0]==0&&beta[1]==0&&beta[2]==0);
  double paths[3]={1,5,2},flows[3]={2,1,7},b[3]={3,0,0};flag=0;
  update_cashflow_kernel<128>(1,3,PayoffPut(4),1,b,paths,&flag,flows);
  assert(flows[0]==2&&flows[1]==1&&flows[2]==7); // exact tie continues
  b[0]=0;update_cashflow_kernel<128>(1,3,PayoffPut(4),1,b,paths,&flag,flows);
  assert(flows[0]==3&&flows[1]==1&&flows[2]==2);
  flag=1;update_cashflow_kernel<128>(1,3,PayoffPut(4),.5,b,paths,&flag,flows);
  assert(flows[0]==1.5&&flows[1]==.5&&flows[2]==1);checks+=12;
  double price=0;compute_sums_kernel<128>(3,flows,.75,price);assert(price==.75);++checks;
}
static void paths_case(int n,int steps,bool call){
  std::vector<double>samples(n*steps),values(n*steps);
  for(int i=0;i<n*steps;++i)samples[i]=(i%7-3)*.125;
  double dt=1.0/steps;
  if(call)generate_paths_kernel<256>(steps,n,PayoffCall(4),dt,3.6,.06,.2,samples.data(),values.data());
  else generate_paths_kernel<256>(steps,n,PayoffPut(4),dt,3.6,.06,.2,samples.data(),values.data());
  for(int p=0;p<n;++p){long double z=0;
    for(int t=0;t<steps;++t){z+=samples[t*n+p];long double stock=(long double)3.6*expl((t+1)*((long double).06-.5L*(long double).2*.2)*dt+(long double).2*sqrtl(dt)*z);
      long double expected=t==steps-1?fmaxl(call?stock-4:4-stock,0):stock;
      assert(fabsl(values[t*n+p]-expected)<=1e-12L*fmaxl(1,fabsl(expected)));++checks;}
  }
}
static long double enumerate(int t,int ups,int n,bool call){
  long double dt=1.L/n,s=.2L,rate=.06L,S=3.6L*expl((2*ups-t)*s*sqrtl(dt));
  long double payoff=fmaxl(call?S-4:4-S,0);
  if(t==n)return payoff;
  long double u=expl(s*sqrtl(dt)),d=1/u,p=(expl(rate*dt)-d)/(u-d);
  return fmaxl(payoff,expl(-rate*dt)*(p*enumerate(t+1,ups+1,n,call)+(1-p)*enumerate(t+1,ups,n,call)));
}
int main(){
  for(int n:{1,3,4,17,255,256,257,511,512,513,1024}){moment_case(n,false);moment_case(n,true);}
  regression();
  for(int n:{1,17,257})for(int t:{1,2,5}){paths_case(n,t,false);paths_case(n,t,true);}
  for(int n:{1,2,4,8,12})for(bool call:{false,true}){
    double actual=call?binomial_tree(n,PayoffCall(4),1.0/n,3.6,.06,.2):binomial_tree(n,PayoffPut(4),1.0/n,3.6,.06,.2);
    assert(fabsl(actual-enumerate(0,0,n,call))<1e-12L);++checks;
  }
  long double d1=(logl(3.6L/4)+(.06L+.5L*.2L*.2L))/.2L,d2=d1-.2L;
  long double call=3.6L*.5L*erfcl(-d1/sqrtl(2.L))-4*expl(-.06L)*.5L*erfcl(-d2/sqrtl(2.L));
  long double put=4*expl(-.06L)*.5L*erfcl(d2/sqrtl(2.L))-3.6L*.5L*erfcl(d1/sqrtl(2.L));
  assert(fabsl(black_scholes_merton_call(1,4,3.6,.06,.2)-call)<1e-12L);
  assert(fabsl(black_scholes_merton_put(1,4,3.6,.06,.2)-put)<1e-12L);
  printf("PASS %llu moments-first3-exclusive-scan/Gram/polynomialregression/betareset/cashflow/GBM/CRR-enumeration/BSM-erfc checks; sourceFP64 thresholds unchanged\n",(unsigned long long)checks);
}
