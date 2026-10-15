#include "capture.h"
#include <cmath>
#include <vector>
#include <algorithm>
#include <cstdlib>
void source_control(unsigned,unsigned,void*,unsigned,unsigned);
static unsigned long long checks=0;
static void check(bool ok){++checks;if(!ok){std::fprintf(stderr,"FAIL check %llu\n",checks);std::exit(1);}}
static U64 initial(unsigned t,unsigned o){
 if(t==0)return o==0?ULONG_MAX:0;
 if(t==1)return o==0?bits(S64(LONG_MAX)):o==1?bits(S64(LONG_MIN)):0;
 return o==0?bits(DBL_MAX):o==1?bits(DBL_MIN):bits(0.0);
}
static U64 truth(unsigned t,unsigned o,U64 n,unsigned repeat){
 // Independent exact wide sum and analytic extrema. No production call.
 unsigned __int128 wide=(unsigned __int128)n*(n+1)/2;
 U64 value=o==0?1:o==1?n:U64(wide*repeat);
 return t==2?bits(double(value)):value;
}
static void production(unsigned t,unsigned o,void*p,unsigned b,unsigned l){
 // Correct object lifetime for the three literal template instantiations.
 U64 u=read_word(p);S64 s=signed_value(u);double f=double_value(u);
 #define CALL(T,P) if(o==0)atomicMinDerived<T>(P,b,l);else if(o==1)atomicMaxDerived<T>(P,b,l);else atomicAddDerived<T>(P,b,l)
 if(t==0){CALL(U64,&u);std::memcpy(p,&u,8);}else if(t==1){CALL(S64,&s);std::memcpy(p,&s,8);}else{CALL(double,&f);std::memcpy(p,&f,8);}
 #undef CALL
}
static void fixtures(){
 for(unsigned b:{1U,2U,5U})for(unsigned l:{1U,7U,16U})for(unsigned r:{1U,3U,9U})for(unsigned t=0;t<3;++t)for(unsigned o=0;o<3;++o){
 U64 a=initial(t,o),s=a;
 for(unsigned k=0;k<r;++k){production(t,o,&a,b,l);source_control(t,o,&s,b,l);check(a==s);check(a==truth(t,o,b*l,k+1));}
 }
 U64 u=7;check(cas_word(&u,8,9)==7&&u==7);check(cas_word(&u,7,9)==7&&u==9);
 u=ULLONG_MAX;check(atomic_add(&u,2ULL)==ULLONG_MAX&&u==1);
 S64 s=-9;check(atomic_min(&s,-12LL)==-9&&s==-12);check(atomic_max(&s,5LL)==-12&&s==5);check(atomic_add(&s,-7LL)==5&&s==-2);
 for(U64 zero:{0ULL,0x8000000000000000ULL}){
 double d=double_value(zero);atomic_min(&d,-0.0);check(bits(d)==zero);atomic_max(&d,0.0);check(bits(d)==zero);
 }
 double nan=double_value(0x7ff8000000000042ULL),d=3;
 atomic_min(&d,nan);check(d==3);atomic_max(&d,nan);check(d==3);
 d=nan;atomic_min(&d,2.0);check(bits(d)==bits(nan));atomic_max(&d,4.0);check(bits(d)==bits(nan));
 check(std::isnan(atomic_add(&d,1.0))&&std::isnan(d));
 d=0x1p53;check(atomic_add(&d,1.0)==0x1p53&&d==0x1p53);atomic_add(&d,2.0);check(d==0x1p53+2.0);
 // Independently enumerate schedule invariants on integer inputs.
 std::vector<int> v={1,2,3,4,5,6};
 do {long long sum=0;int lo=99,hi=0;for(int x:v){sum+=x;lo=std::min(lo,x);hi=std::max(hi,x);}check(sum==21&&lo==1&&hi==6);}while(std::next_permutation(v.begin(),v.end()));
}
int main(int argc,char**argv){
 fixtures();
 if(argc==2){
 FILE*f=std::fopen(argv[1],"rb");check(f!=nullptr);
 U64 h[4],before[9],after[9];Phase p[9];
 check(std::fread(h,sizeof h,1,f)==1);check(std::fread(before,sizeof before,1,f)==1);
 check(std::fread(p,sizeof p,1,f)==1);check(std::fread(after,sizeof after,1,f)==1);check(std::fgetc(f)==EOF);check(std::fclose(f)==0);
 check(h[0]==0x4341533030303031ULL&&h[1]==BOUND&&h[2]>0&&h[2]<=INT_MAX&&h[3]==9);
 for(unsigned t=0;t<3;++t)for(unsigned o=0;o<3;++o)check(before[t*3+o]==initial(t,o));
 for(unsigned k=0;k<9;++k){unsigned t=k%3,o=k/3;unsigned calls=o==2?1:unsigned(h[2]);
 check(p[k].type==t&&p[k].operation==o&&p[k].calls==calls&&p[k].bound==BOUND);
 U64 a=before[t*3+o];check(p[k].host_before==a&&p[k].copy_in==a);
 // Full original helper replay: every physical call, every logical tid.
 for(unsigned r=0;r<calls;++r)source_control(t,o,&a,NUM_BLOCKS,BLOCK_SIZE);
 check(p[k].device_after==a&&p[k].host_after==a&&after[t*3+o]==a);
 check(a==truth(t,o,BOUND,1));
 }
 }
 std::printf("PASS source replay + independent math; checks=%llu\n",checks);
}
