#include "permute.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <climits>
static uint64_t checks=0;
static void need(bool b,const char *why){++checks;if(!b){std::fprintf(stderr,"FAIL %s check=%llu\n",why,(unsigned long long)checks);std::exit(2);}}
static uint32_t bits(float x){uint32_t u;std::memcpy(&u,&x,4);return u;}
static float word(uint32_t u){float x;std::memcpy(&x,&u,4);return x;}
struct Rng {
 uint32_t state[31]; int front=3,rear=0;
 Rng(){state[0]=1;for(int i=1;i<31;i++)state[i]=16807ULL*state[i-1]%2147483647;for(int i=0;i<310;i++)next();}
 uint32_t next(){uint32_t v=state[front]+state[rear];state[front]=v;if(++front==31)front=0;if(++rear==31)rear=0;return v>>1;}
};
// Exact unsigned-integer -> IEEE binary32 round-to-nearest, ties-even.
static uint32_t encode(uint32_t n) {
 if(!n)return 0;
 int e=0;for(uint32_t t=n;t>>1;t>>=1)++e;
 uint32_t m;
 if(e<=23)m=n<<(23-e);
 else {int shift=e-23;m=n>>shift;uint32_t rem=n&((1u<<shift)-1),half=1u<<(shift-1);
  if(rem>half||(rem==half&&(m&1)))++m;
  if(m==(1u<<24)){m>>=1;++e;}
 }
 return uint32_t(e+127)<<23|(m&0x7fffff);
}
static uint32_t random_word(uint32_t raw) {
 // Original float(rand()) / float(RAND_MAX), with latter rounded to2^31;
 // double *2-1 then binary32 assignment. Exact signed dyadic numerator/2^30.
 uint32_t u=encode(raw);uint32_t rounded=0;
 if(raw){int e=int(u>>23)-127;uint32_t m=(u&0x7fffff)|0x800000;rounded=e>=23?m<<(e-23):m>>(23-e);}
 int64_t numerator=int64_t(rounded)-(1LL<<30);
 if(!numerator)return 0;
 uint32_t sign=numerator<0?0x80000000u:0;
 uint32_t magnitude=uint32_t(numerator<0?-numerator:numerator);
 return sign|(encode(magnitude)-(30u<<23));
}
static void all_math(const float *input,const float *out,const float *cpu,int B,int T,int C,int H) {
 size_t s=size_t(B)*T*C;
 std::vector<unsigned char> seen(3*s,0);
 // Iterate INPUT coordinates, not output index decomposition in production.
 for(int b=0;b<B;b++)for(int t=0;t<T;t++)for(int sel=0;sel<3;sel++)
  for(int h=0;h<H;h++)for(int k=0;k<C/H;k++){
   size_t src=((((size_t(b)*T+t)*3+sel)*H+h)*(C/H)+k);
   size_t dst=((((size_t(sel)*B+b)*H+h)*T+t)*(C/H)+k);
   need(dst<3*s&&!seen[dst],"independent coordinate injection");seen[dst]=1;
   need(bits(out[dst])==bits(input[src]),"allactual integer tensor permutation bits");
   need(bits(out[dst])==bits(cpu[dst]),"allactual literal CPU reference bits");
  }
 for(auto v:seen)need(v==1,"surjective tensor permutation");
}
static void fixtures() {
 Rng rng;std::srand(1);
 for(int i=0;i<100000;i++){uint32_t r=std::rand();need(r==rng.next(),"independent libc RNG");float f=((float)r/RAND_MAX)*2.0-1.0;need(bits(f)==random_word(r),"integer IEEE RNG normalization");}
 uint32_t special[]={0,1,0x7fffff,0x800000,0x1000001,0x40000001,0x7fffffff};
 for(auto r:special){float f=((float)r/RAND_MAX)*2.0-1.0;need(bits(f)==random_word(r),"controlled integer rounding boundary");}
 uint64_t expected=permute_calls();
 for(int B:{1,2})for(int T:{1,3,17})for(int C:{12,24})for(int H:{3,6,12}){
  size_t s=size_t(B)*T*C;std::vector<float> in(3*s),out(3*s+2),cpu(3*s);
  for(size_t i=0;i<3*s;i++)in[i]=word(uint32_t(i*2654435761u)); // includes arbitrary IEEE payloads, copied, not arithmetic
  permuate_cpu(in.data(),cpu.data(),cpu.data()+s,cpu.data()+2*s,B,T,C,H);
  for(int block:{32,64,128,256,512,1024}){
   for(auto &v:out)v=word(0xdeadbeef);
   permute(out.data()+1,in.data(),B,T,C,H,block);++expected;
   need(bits(out.front())==0xdeadbeef&&bits(out.back())==0xdeadbeef,"output canaries");
   all_math(in.data(),out.data()+1,cpu.data(),B,T,C,H);
  }
 }
 need(permute_calls()==expected,"all actual fixture kernel calls");
 std::printf("PASS fixtures checks=%llu calls=%llu\n",(unsigned long long)checks,(unsigned long long)expected);
}
static void read(FILE *f,void *p,size_t n){need(std::fread(p,1,n,f)==n,"complete frame");}
static void artifact(const char *path,bool standard) {
 FILE *f=std::fopen(path,"rb");need(f,"open capture");
 uint64_t magic,draws,digest;uint32_t dims[2];read(f,&magic,8);read(f,dims,8);read(f,&draws,8);read(f,&digest,8);
 need(magic==0x5045524d55544531ULL,"capture magic");
 need(dims[0]>0&&dims[0]<=INT_MAX/(3*1024*768)&&dims[1]>0&&dims[1]<=INT_MAX,"dimensions");
 if(standard)need(dims[0]==8&&dims[1]==100,"original8 100");
 const int B=dims[0],T=1024,C=768,H=12;size_t s=size_t(B)*T*C;
 std::vector<float> input(3*s),cpu(3*s),out(3*s),literal(3*s);
 read(f,input.data(),3*s*4);read(f,cpu.data(),3*s*4);read(f,out.data(),3*s*4);
 permuate_cpu(input.data(),literal.data(),literal.data()+s,literal.data()+2*s,B,T,C,H);
 for(size_t i=0;i<3*s;i++)need(bits(cpu[i])==bits(literal[i]),"ALL captured sourceCPU output");
 all_math(input.data(),out.data(),cpu.data(),B,T,C,H);
 Rng rng;uint64_t actual_digest=1469598103934665603ULL;
 for(size_t i=0;i<9*s;i++){
  uint32_t w=random_word(rng.next());actual_digest=(actual_digest^w)*1099511628211ULL;
  if(i<3*s)need(bits(input[i])==w,"ALL captured input RNG bit words");
 }
 need(draws==9*s&&digest==actual_digest,"ALL9S initialization draw count/actual float digest (unused arrays digest only)");
 uint64_t expected_calls=0;
 for(int phase=0;phase<2;phase++)for(int block:{32,64,128,256,512,1024}){
  uint64_t rec[3];read(f,rec,24);expected_calls+=phase?dims[1]:1;
  need(rec[0]==unsigned(block)&&rec[1]==unsigned(phase)&&rec[2]==expected_calls,"ALL12 observed whole-output comparisons/call receipts");
 }
 need(std::fgetc(f)==EOF&&!std::ferror(f),"no trailing bytes");need(!std::fclose(f),"close capture");
 need(permute_calls()==0,"artifact validator never invokes production kernel");
 std::printf("PASS actual fields=%zu checks=%llu calls=%llu (12 observations; not every timed intermediate)\n",9*s,(unsigned long long)checks,(unsigned long long)expected_calls);
}
int main(int argc,char **argv){
 if(argc==1){fixtures();return 0;}
 if(argc==3&&(!std::strcmp(argv[1],"--capture")||!std::strcmp(argv[1],"--standard"))){artifact(argv[2],!std::strcmp(argv[1],"--standard"));return 0;}
 std::fprintf(stderr,"usage: accuracy [--capture|--standard FILE]\n");return 1;
}
