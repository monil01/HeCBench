// Test-only stable cursor oracle, order/multiset and exact partition math.
// No new templates; instantiate only the original source templates.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <float.h>
#include <string.h>
#include <vector>
#include <algorithm>
struct Tagged {
  uint32_t key,origin,index;
  Tagged(uint32_t value=0):key(value),origin(0),index(0) {}
};
static bool operator>(const Tagged&a,const Tagged&b){return a.key>b.key;}
static bool operator<=(const Tagged&a,const Tagged&b){return a.key<=b.key;}
static Tagged positiveInfinity(Tagged){return Tagged(UINT32_MAX);}
static Tagged negativeInfinity(Tagged){return Tagged(0);}
#include "kernels.h"
static uint64_t checks;
static void require(bool ok,const char *why){
  ++checks;if(!ok){fprintf(stderr,"FAIL %s\n",why);exit(1);}
}
#define CHECK_TYPE(T,NAME) \
static void check_##NAME(size_t n,int blocks,int pattern) { \
  T maximum=getPositiveInfinity<T>(); \
  std::vector<T>a(n+1024,maximum),b(n+1024,maximum),c(2*n+1024); \
  std::vector<uint32_t>p(2*(blocks+1)); \
  for(size_t i=0;i<n;++i) { \
    if(pattern==0){a[i]=(T)(2*i+1);b[i]=(T)(2*i+2);} \
    if(pattern==1){a[i]=(T)(i/7+1);b[i]=(T)(i/5+1);} \
    if(pattern==2){a[i]=(T)1;b[i]=(T)1;} \
    if(pattern==3){a[i]=(T)(i+1);b[i]=(T)(n+i+1);} \
    if(pattern==4){a[i]=(T)(n+i+1);b[i]=(T)(i+1);} \
  } \
  workloadDiagonals<T>(blocks,a.data(),n,b.data(),n,p.data()); \
  mergeSinglePath<T,false,false>(blocks,128,a.data(),n,b.data(),n,p.data(),c.data(),2*n); \
  size_t x=0,y=0; \
  for(size_t d=0;d<=2*n;++d) { \
    for(int block=0;block<=blocks;++block)if((uint64_t)block*(2*n)/blocks==d){ \
      require(p[block]==x,"stable partition A count"); \
      require(p[block+blocks+1]==y,"stable partition B count"); \
    } \
    if(d==2*n)break; \
    bool takeA=x<n && (y==n || !(a[x]>b[y])); \
    const T &expected=takeA?a[x++]:b[y++]; \
    require(!memcmp(&expected,&c[d],sizeof(T)),"stable full cursor/multiset"); \
    if(d)require(!(c[d-1]>c[d]),"full output order"); \
  } \
  require(x==n && y==n,"all input elements consumed"); \
}
CHECK_TYPE(uint32_t,u32)
CHECK_TYPE(float,f32)
CHECK_TYPE(uint64_t,u64)
CHECK_TYPE(double,f64)
#undef CHECK_TYPE
static void tagged_ties(size_t n) {
  const int blocks=112;
  std::vector<Tagged>a(n+1024,Tagged(UINT32_MAX)),b=a,c(2*n+1024);
  std::vector<uint32_t>p(2*(blocks+1));
  for(size_t i=0;i<n;++i){
    a[i].key=i/11+1;a[i].origin=1;a[i].index=i;
    b[i].key=i/7+1;b[i].origin=2;b[i].index=i;
  }
  workloadDiagonals<Tagged>(blocks,a.data(),n,b.data(),n,p.data());
  mergeSinglePath<Tagged,false,false>(blocks,128,a.data(),n,b.data(),n,p.data(),c.data(),2*n);
  size_t x=0,y=0;
  for(size_t d=0;d<2*n;++d){
    bool take=x<n && (y==n || a[x].key<=b[y].key);
    const Tagged &ref=take?a[x++]:b[y++];
    require(c[d].key==ref.key && c[d].origin==ref.origin && c[d].index==ref.index,
            "tagged ties: A first and within-input stability");
  }
}
int main(int argc,char **argv) {
  if(argc==2){
    uint32_t a[1025]={1},b[1025]={1},c[1026]={},p[226]={};
    if(!strcmp(argv[1],"zero"))workloadDiagonals<uint32_t>(112,a,0,b,1,p);
    if(!strcmp(argv[1],"threads"))mergeSinglePath<uint32_t,false,false>(112,64,a,1,b,1,p,c,2);
    if(!strcmp(argv[1],"output"))mergeSinglePath<uint32_t,false,false>(112,128,a,1,b,1,p,c,3);
    fprintf(stderr,"FAIL expected dimension rejection\n");return 2;
  }
  const size_t sizes[]={1,2,3,15,16,17,31,32,33,63,64,65,127,128,129,255,256,257,511,512,513,1023,1024,1025};
  const int grids[]={1,2,7,112};
  for(size_t n:sizes)for(int blocks:grids)for(int pattern=0;pattern<5;++pattern){
    check_u32(n,blocks,pattern);check_f32(n,blocks,pattern);
    check_u64(n,blocks,pattern);check_f64(n,blocks,pattern);
  }
  for(int pattern=0;pattern<5;++pattern){
    check_u32(100000,112,pattern);check_f32(100000,112,pattern);
    check_u64(100000,112,pattern);check_f64(100000,112,pattern);
  }
  for(size_t n:sizes)tagged_ties(n);
  printf("PASS %llu exact stable-merge/order/multiset/partition/tagged-tie checks; all4types, small/tail/full100000, grids1/2/7/112\n",
         (unsigned long long)checks);
}
