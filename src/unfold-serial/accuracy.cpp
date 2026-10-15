#include "unfold.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <climits>
#include <vector>
static uint64_t checks=0;
static void need(bool b,const char *why){++checks;if(!b){std::fprintf(stderr,"FAIL %s checks=%llu\n",why,(unsigned long long)checks);std::exit(2);}}
struct Rng{uint32_t state[31];int front=3,rear=0;Rng(){state[0]=123;for(int i=1;i<31;i++)state[i]=16807ULL*state[i-1]%2147483647;for(int i=0;i<310;i++)next();}uint32_t next(){uint32_t v=state[front]+state[rear];state[front]=v;if(++front==31)front=0;if(++rear==31)rear=0;return v>>1;}};
static void fixtures(){
 Rng rng;std::srand(123);for(int i=0;i<100000;i++)need(unsigned(std::rand())==rng.next(),"independent glibc recurrence");
 uint64_t calls=0;
 for(int n:{1,2,63,64,65,127,128,129,255,256,257,513})
 for(int dim:{0,1,3,7})for(int size:{1,2,5})for(int step:{1,2,4})
 for(int stride:{1,2})for(int last:{1,3}){
  std::vector<int> in(n+64),out(n+2,-1234567);std::vector<int64_t> expected(n);
  for(size_t i=0;i<in.size();i++)in[i]=int(i*73%201)-100;
  for(int i=0;i<n;i++){out[i+1]=i%11;expected[i]=i%11;}
  // Independent incidence enumeration of ALL candidate source folds, not
  // production left/right-fold bound calculation. Retain source's pointer offset.
  for(int fold=0;fold<n;fold++)if(fold*step<=dim&&dim<fold*step+size)
   for(int i=0;i<n;i++)expected[i]+=7LL*in[i+fold*stride+(dim-fold*step)*last];
  for(int repeat=0;repeat<7;repeat++){unfold_backward_internal(out.data()+1,in.data(),dim,size,step,stride,last,n);++calls;}
  need(out.front()==-1234567&&out.back()==-1234567,"output canaries/tail geometry");
  for(int i=0;i<n;i++)need(out[i+1]==expected[i],"wide scatter-incidence/cumulative7calls");
 }
 need(unfold_calls()==calls,"all physical fixture calls");
 int in[]={0,1,255},ok[]={0,7,1785},bad[]={0,7,1784};
 need(native_check(3,7,in,ok)&&!native_check(3,7,in,bad),"original exact native equality");
 std::printf("PASS fixtures checks=%llu physical_calls=%llu\n",(unsigned long long)checks,(unsigned long long)calls);
}
static void read(FILE*f,void*p,size_t n){need(std::fread(p,1,n,f)==n,"complete actual frame");}
static void artifact(const char *path,bool standard){
 FILE*f=std::fopen(path,"rb");need(f,"open actual frame");uint64_t h[4];read(f,h,32);
 need(h[0]==0x554e464f4c443031ULL&&h[1]>=1&&h[1]<=INT_MAX-255&&h[2]>=1&&h[2]<=INT_MAX&&h[3]==h[2],"header/physicalcalls");
 if(standard)need(h[1]==10000000&&h[2]==1000,"original10m1000");
 int n=int(h[1]),repeat=int(h[2]);std::vector<int> in(n),out(n);
 read(f,in.data(),size_t(n)*4);read(f,out.data(),size_t(n)*4);
 Rng rng;
 for(int i=0;i<n;i++){need(in[i]==int(rng.next()%256),"ALL actual seed123 input RNG");
  int64_t truth=int64_t(in[i])*repeat;need(truth<=INT_MAX,"defined source cumulative int");
  need(out[i]==truth,"ALL actual exact wide identity-incidence accumulated output");
 }
 need(native_check(n,repeat,in.data(),out.data()),"ALL actual original CPU native predicate");
 need(std::fgetc(f)==EOF&&!std::ferror(f),"exact EOF");need(std::fclose(f)==0,"capture close");
 need(unfold_calls()==0,"artifact does not execute production");
 std::printf("PASS ALLactual input/output/sourceCPU+wideidentity+RNG n=%d repeat=%d checks=%llu\n",n,repeat,(unsigned long long)checks);
}
int main(int argc,char **argv){
 if(argc==1){fixtures();return 0;}
 if(argc==3&&(!std::strcmp(argv[1],"--capture")||!std::strcmp(argv[1],"--standard"))){artifact(argv[2],!std::strcmp(argv[1],"--standard"));return 0;}
 std::fprintf(stderr,"usage accuracy [--capture|--standard FILE]\n");return 1;
}
