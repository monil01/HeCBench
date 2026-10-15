// Validation only: independently derived prefix-function matcher, not a kernel.
#define main ssProductionMain
#include "main.cpp"
#undef main
#include <cassert>
#include <numeric>
static uint queue1max=0,queue2max=0;
void ssPhaseAudit(unsigned,uint a,uint b,uint){
  assert(a<512&&b<512);queue1max=std::max(queue1max,a);queue2max=std::max(queue2max,b);
}
static uchar fold(uchar c){return c>=65&&c<=90?c+32:c;}
static std::vector<uint> prefixFind(const std::vector<uchar>&t,const std::string&p){
  std::vector<uint>failure(p.size(),0),out;
  for(uint i=1,j=0;i<p.size();++i){
    while(j&&fold(p[i])!=fold(p[j]))j=failure[j-1];
    if(fold(p[i])==fold(p[j]))++j;
    failure[i]=j;
  }
  for(uint i=0,j=0;i<t.size();++i){
    while(j&&fold(t[i])!=fold(p[j]))j=failure[j-1];
    if(fold(t[i])==fold(p[j]))++j;
    if(j==p.size()){out.push_back(i+1-j);j=failure[j-1];}
  }
  return out;
}
static uint64_t checks=0,cases=0;
static void run(const std::vector<uchar>&t,const std::string&p,uint maximum,bool second){
  uint positions=t.size()-p.size()+1,groups=(positions+maximum-1)/maximum;
  std::vector<uint>counts(groups+2,0xdeadbeef),raw(positions+2,0xdeadbeef);
  auto expected=prefixFind(t,p),cpu=sourceCpuFind(t.data(),t.size(),p);
  assert(cpu==expected);
  for(int repetition=0;repetition<3;++repetition){
    bool ok=p.size()==1?searchNaive(t.data(),t.size(),(const uchar*)p.data(),p.size(),raw.data()+1,counts.data()+1,groups,maximum):
      searchLoadBalance(t.data(),t.size(),(const uchar*)p.data(),p.size(),raw.data()+1,counts.data()+1,groups,maximum,second);
    assert(ok&&raw.front()==0xdeadbeef&&raw.back()==0xdeadbeef&&counts.front()==0xdeadbeef&&counts.back()==0xdeadbeef);
    std::vector<uint>actual;
    for(uint g=0;g<groups;++g){
      uint wanted=0;for(uint x:expected)wanted+=x/maximum==g;
      assert(counts[g+1]==wanted);
      for(uint i=0;i<counts[g+1];++i){uint x=raw[1+g*maximum+i];assert(x/maximum==g&&x<positions);actual.push_back(x);++checks;}
    }
    std::sort(actual.begin(),actual.end());assert(actual==expected);checks+=t.size()+groups;
  }
  ++cases;
}
int main(){
  for(uint n:{1u,2u,16u,17u,31u,32u})for(uint pos:{1u,2u,255u,256u,257u,511u,512u,513u,131071u,131072u,131073u}){
    std::string p(n,'a');std::vector<uchar>t(pos+n-1,'A');
    for(uint maximum:{257u,131072u})run(t,p,maximum,n>16);
    if(n>1){t.assign(t.size(),'x');std::copy(p.begin(),p.end(),t.end()-n);run(t,p,131072,n>16);}
  }
  uint rng=123456789;
  for(uint n=1;n<=32;++n)for(uint z=0;z<6;++z){
    if(n>1&&n<17&&z==5)continue;
    std::vector<uchar>t(1024+n);
    for(auto&c:t){rng=1664525*rng+1013904223;c=uchar(rng>>24);}
    std::string p;for(uint i=0;i<n;++i)p+=char(t[100+i]);
    std::copy(p.begin(),p.end(),t.end()-n);
    run(t,p,257,n>16);
  }
  // Force almost full first-level and second-level queues: a partial round
  // leaves255 pending, followed by256 new first-filter hits.
  for(uint offset:{0u,1u,255u}){
    std::vector<uchar>t(4096,'a');t[offset]='x';t[350]='x';t[700]='x';run(t,std::string(17,'a'),4096,true);
  }
  assert(queue1max>256&&queue2max>256);
  std::vector<uint>counts={3,3},raw={0,1,2,999,4,5,6},gold={0,1,2,4,5,6};
  assert(verify(counts.data(),2,raw.data(),4,gold,7)==0);
  raw={0,1,2,999,4,5,6};counts={3,2};assert(verify(counts.data(),2,raw.data(),4,gold,7)!=0);
  uchar text[32]={},pattern[32]={};uint result[32]={},count[1]={};
  assert(!searchNaive(text,32,pattern,2,result,count,1,32));
  assert(!searchLoadBalance(text,32,pattern,17,result,count,1,32,false));
  assert(!searchLoadBalance(text,32,pattern,9,result,count,1,32,true));
  assert(!searchLoadBalance(text,32,pattern,17,result,count,2,32,true));
  printf("PASS independent KMP/source-BMH/kernel cases=%llu checks=%llu queues=%u,%u; intentional verifier-negative above\n",(unsigned long long)cases,(unsigned long long)checks,queue1max,queue2max);
}
