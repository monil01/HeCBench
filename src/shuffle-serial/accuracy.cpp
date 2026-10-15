#include "shuffle.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cmath>
#include <climits>
static uint64_t checks=0;
static void need(bool b,const char *s){++checks;if(!b){std::fprintf(stderr,"FAIL %s checks=%llu\n",s,(unsigned long long)checks);std::exit(2);}}
static uint32_t bits(float x){uint32_t u;std::memcpy(&u,&x,4);return u;}
static float value(uint32_t u){float x;std::memcpy(&x,&u,4);return x;}
static uint32_t encode(uint32_t n){
 if(!n)return 0;
 int e=0;for(uint32_t t=n;t>>1;t>>=1)++e;uint32_t m;
 if(e<=23)m=n<<(23-e);
 else{int sh=e-23;m=n>>sh;uint32_t rem=n&((1u<<sh)-1),half=1u<<(sh-1);if(rem>half||(rem==half&&(m&1)))++m;if(m==(1u<<24)){m>>=1;++e;}}
 return uint32_t(e+127)<<23|(m&0x7fffff);
}
static uint32_t init_word(uint32_t i){
 if(!i)return 0;
 uint32_t u=encode(i),m=(u&0x7fffff)|0x800000;int e=int(u>>23)-127;
 uint32_t rounded=e>=23?m<<(e-23):m>>(23-e);
 return encode(10u*rounded);
}
static void fixtures(){
 for(uint32_t i:{0u,1u,3u,16777215u,16777216u,16777217u,33554431u,134217727u})need(init_word(i)==bits(float(i)*10.0f),"two-stage integer IEEE rounding boundaries");
 int out[256];
 for(int sg:{8,16,32}){
  bcast_xor(out,sg);int exact=sg*(sg-1)/2;
  for(int x:out)need(x==exact,"independent subgroup finite sum");
  for(int pattern:{0,1,-1,INT_MIN,INT_MAX,-559038737}){
   bcast_pattern(pattern,out,sg);for(int x:out)need(x==pattern,"actual source-lane0 broadcast");
  }
  for(int n:{32,64,256,1024}){
   std::vector<float> input(n),out(n+2),cpu(n);
   for(int i=0;i<n;i++)input[i]=value(uint32_t(i)*2654435761u);
   out.front()=value(0xdeadbeef);out.back()=value(0xdeadbeef);
   transpose_shfl(out.data()+1,input.data(),n,sg);
   matrixTransposeCPUReference(cpu.data(),input.data(),n/sg,sg);
   need(bits(out.front())==0xdeadbeef&&bits(out.back())==0xdeadbeef,"guarded block exchange canaries");
   for(int i=0;i<n;i++){
    // XOR on power-of-two group bit fields is an independent involution.
    int dst=i^(sg-1);need(dst>=0&&dst<n&&(dst^(sg-1))==i,"bijection/inverse");
    need(bits(out[dst+1])==bits(input[i]),"arbitrary IEEE payload bit transport");
    need(bits(cpu[i])==bits(out[i+1]),"literal source CPU all cells");
   }
  }
 }
 std::printf("PASS fixtures checks=%llu (synchronous broadcast stages/block loads)\n",(unsigned long long)checks);
}
static void read(FILE*f,void*p,size_t n){need(std::fread(p,1,n,f)==n,"complete actual capture");}
static void artifact(const char*path,bool standard){
 FILE*f=std::fopen(path,"rb");need(f,"open");uint64_t h[4];read(f,h,32);
 need(h[0]==0x53485546464c4531ULL&&h[1]>=32&&h[1]<=(1<<27)&&h[1]%32==0&&h[2]>=1&&h[2]<=INT_MAX&&h[3]>=1&&h[3]<=INT_MAX,"full header");
 if(standard)need(h[1]==(1<<27)&&h[2]==200000&&h[3]==100,"original200000100/2^27");
 for(int pat=0;pat<2;pat++)for(int sg:{8,16,32}){
  uint64_t record[3];int out[256];read(f,record,24);read(f,out,sizeof(out));
  need(record[0]==unsigned(sg)&&record[1]==unsigned(pat)&&record[2]==2*h[2],"all6actualwarm-plus-timed broadcast call counts");
  for(int x:out)need(pat?uint32_t(x)==0xdeadbeefU:x==sg*(sg-1)/2,"ALL actual broadcast words vs independent algebra");
 }
 int n=int(h[1]);std::vector<float> input(n),out(n),cpu(n);read(f,input.data(),size_t(n)*4);
 for(int i=0;i<n;i++)need(bits(input[i])==init_word(i),"ALL actual input vs integer IEEE initialization");
 for(int sg:{8,16,32}){
  uint64_t record[3];read(f,record,24);read(f,out.data(),size_t(n)*4);
  need(record[0]==unsigned(sg)&&record[1]==2*h[3]&&record[2]==1,"all3actualwarm-plus-timed transpose calls/whole actualCPU bits");
  matrixTransposeCPUReference(cpu.data(),input.data(),n/sg,sg);
  for(int i=0;i<n;i++){
   int dst=i^(sg-1);
   need(dst>=0&&dst<n&&(dst^(sg-1))==i,"ALL independent bijection/inverse");
   need(bits(out[dst])==bits(input[i]),"ALL actual exact XOR-permutation bits");
   need(bits(out[i])==bits(cpu[i]),"ALL literal original CPU output bits");
  }
 }
 need(std::fgetc(f)==EOF&&!std::ferror(f),"EOF");need(std::fclose(f)==0,"close");
 for(int sg:{8,16,32})need(!broadcast_calls(sg,false)&&!broadcast_calls(sg,true)&&!transpose_calls(sg),"artifact never calls production");
 std::printf("PASS ALLactual broadcast/input/3outputs/sourceCPU/integerIEEE/XOR-bijection n=%d checks=%llu; final snapshots, not every timed intermediate\n",n,(unsigned long long)checks);
}
int main(int argc,char**argv){
 if(argc==1){fixtures();return 0;}
 if(argc==3&&(!std::strcmp(argv[1],"--standard")||!std::strcmp(argv[1],"--capture"))){artifact(argv[2],!std::strcmp(argv[1],"--standard"));return 0;}
 std::fprintf(stderr,"usage accuracy [--capture|--standard FILE]\n");return 1;
}
