#include "filter.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <climits>
#include <random>
#include <vector>
static uint64_t checks=0;
static void need(bool b,const char*s){++checks;if(!b){std::fprintf(stderr,"FAIL %s checks=%llu\n",s,(unsigned long long)checks);std::exit(2);}}
static void fixtures(){
 uint64_t calls=0;
 for(int n:{1,2,3,7,63,64,65,255,256,257,513})for(int bs:{1,2,3,7,64,256,1024})for(int pat=0;pat<5;pat++){
  std::vector<int> in(n),out(n+2,-123456789),cpu(n);
  for(int i=0;i<n;i++)in[i]=pat==0?0:pat==1?-17:pat==2?INT_MAX:pat==3?(i%2?INT_MIN:INT_MAX):int(i*73%23)-11;
  int count=0;
  for(int rep=0;rep<3;rep++){
   for(int i=0;i<n;i++)out[i+1]=-123456789;
   int got=filter_shared(out.data()+1,in.data(),n,bs);++calls;
   count=0;
   // Independent all-prior-predicates prefix-rank definition, not a local/global
   // block counter or a second invocation of the production kernel.
   for(int i=0;i<n;i++)if(in[i]>0){
    int rank=0;for(int j=0;j<i;j++)rank+=in[j]>0;
    need(out[rank+1]==in[i],"independent predicate rank and exact payload");++count;
   }
   need(count==got,"all positive predicate cardinality/reset");
   need(out.front()==-123456789&&out.back()==-123456789,"canaries/tail boundaries");
   for(int i=got;i<n;i++)need(out[i+1]==-123456789,"unwritten suffix untouched");
  }
  int source=filter_source(cpu.data(),in.data(),n);
  need(source==count&&!std::memcmp(cpu.data(),out.data()+1,size_t(count)*4),"literal sourceCPU prefix");
 }
 need(filter_calls()==calls,"all physical fixture calls");
 std::printf("PASS independent predicate-rank/reset/duplicates/extremes/source fixtures checks=%llu calls=%llu\n",(unsigned long long)checks,(unsigned long long)calls);
}
static void read(FILE*f,void*p,size_t n){if(n)need(std::fread(p,1,n,f)==n,"complete actual frame");}
static void artifact(const char*path,bool standard){
 FILE*f=std::fopen(path,"rb");need(f,"open");uint64_t h[6];read(f,h,sizeof(h));
 need(h[0]==0x46494c5445523031ULL&&h[1]>=1&&h[1]<=INT_MAX&&h[2]>=1&&h[2]<=INT_MAX&&h[3]>=1&&h[3]<=INT_MAX&&h[4]<=h[1]&&h[5]==h[3],"header and actual physicalcalls");
 if(standard)need(h[1]==100000000&&h[2]==256&&h[3]==100,"original100m256100");
 int n=int(h[1]),count=int(h[4]);std::vector<int> input(n),before(count),after(count),cpu(n),replay(n);
 read(f,input.data(),size_t(n)*4);read(f,before.data(),size_t(count)*4);read(f,after.data(),size_t(count)*4);
 uint64_t footer[2];read(f,footer,sizeof(footer));need(footer[0]==1&&footer[1]==1,"whole actualCPU prefix-before-sort and sorted/native agreement");
 need(std::fgetc(f)==EOF&&!std::ferror(f),"exact EOF");need(!std::fclose(f),"close");
 for(int i=0;i<n;i++)replay[i]=i-n/2;
 std::mt19937 g;g.seed(19937);std::shuffle(replay.begin(),replay.end(),g);
 std::vector<unsigned char> seen((uint64_t(n)+7)/8,0);
 for(int i=0;i<n;i++){
  need(input[i]==replay[i],"ALL actual source19937/stdshuffle input order (selectedstdlib)");
  int64_t index=int64_t(input[i])+n/2;need(index>=0&&index<n,"exact input range");
  unsigned char mask=1u<<(index&7);
  need(!(seen[size_t(index)>>3]&mask),"input permutation no duplicate");seen[size_t(index)>>3]|=mask;
 }
 for(int i=0;i<n;i++)need((seen[size_t(i)>>3]>>(i&7))&1,"input permutation fullcoverage");
 need(count==n-n/2-1,"independent exact positive subset cardinality");
 int c=filter_source(cpu.data(),input.data(),n);need(c==count,"ALL actual sourceCPU count");
 for(int i=0;i<count;i++){need(before[i]==cpu[i],"ALL actual original CPU pre-sort prefix");need(after[i]==i+1,"ALL actual sorted positive subset exact integer truth");}
 std::sort(cpu.begin(),cpu.begin()+count);
 for(int i=0;i<count;i++)need(after[i]==cpu[i],"ALL actual sourceCPU sorted prefix");
 need(!filter_calls(),"artifact never invokes production");
 std::printf("PASS ALLactual input/permutation/sourceRNG/presort/sorted/sourceCPU/exactpositive-subset n=%d count=%d checks=%llu\n",n,count,(unsigned long long)checks);
}
int main(int argc,char**argv){
 if(argc==1){fixtures();return 0;}
 if(argc==3&&(!std::strcmp(argv[1],"--standard")||!std::strcmp(argv[1],"--capture"))){artifact(argv[2],!std::strcmp(argv[1],"--standard"));return 0;}
 std::fprintf(stderr,"usage accuracy [--capture|--standard FILE]\n");return 1;
}
