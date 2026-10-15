// Alternate test-only backend counts physical logical-lane loads/publications.
#include "types.h"
#include <cstdio>
#include <cstdlib>
static U64 reads,publishes;
U64 read_word(const void*p){++reads;U64 x;std::memcpy(&x,p,8);return x;}
U64 cas_word(void*p,U64 a,U64 b){++publishes;U64 x;std::memcpy(&x,p,8);if(x==a)std::memcpy(p,&b,8);return x;}
int main(){
 for(unsigned t=0;t<3;++t)for(unsigned o=0;o<3;++o){
 U64 u=o==0?ULONG_MAX:0;S64 s=o==0?LONG_MAX:o==1?LONG_MIN:0;double f=o==0?DBL_MAX:o==1?DBL_MIN:0;
 reads=publishes=0;
 for(unsigned r=0;r<3;++r){
 #define CALL(T,P) if(o==0)atomicMinDerived<T>(P,NUM_BLOCKS,BLOCK_SIZE);else if(o==1)atomicMaxDerived<T>(P,NUM_BLOCKS,BLOCK_SIZE);else atomicAddDerived<T>(P,NUM_BLOCKS,BLOCK_SIZE)
 if(t==0){CALL(U64,&u);}else if(t==1){CALL(S64,&s);}else{CALL(double,&f);}
 #undef CALL
 }
 if(reads!=3ULL*BOUND||publishes!=(o==0?1ULL:o==1?U64(BOUND):3ULL*BOUND))return 1;
 }
 std::puts("PASS all 9 kernels: 7077888 physical lane reads; first-min, each-first-max and every-add CAS publications exact");
}
