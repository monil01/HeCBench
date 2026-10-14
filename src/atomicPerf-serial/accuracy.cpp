// Diagnostic hooks observe every real update and every team scratch result.
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include "math_oracle.h"
static uint64_t checks=0,events=0;
static int active_family,active_n,active_offset;
static unsigned teams,width;
static std::vector<unsigned char> seen;
static std::vector<long double> shared;
static void need(bool ok,const char *label) {
  ++checks;if(!ok){fprintf(stderr,"FAIL check%llu family%d n%d: %s\n",(unsigned long long)checks,active_family,active_n,label);exit(1);}
}
static uint64_t lane_count(unsigned team,unsigned lane) {
  uint64_t first=uint64_t(team)*256+lane,stride=uint64_t(teams)*256;
  return first<uint64_t(active_n)?(active_n-1-first)/stride+1:0;
}
static uint64_t scratch_count(unsigned team,unsigned slot) {
  if(active_family==3)return lane_count(team,slot);
  if(active_family==5&&slot!=unsigned(active_offset))return 0;
  uint64_t count=0;
  unsigned start=active_family==4?slot:0,step=active_family==4?32:1;
  for(unsigned lane=start;lane<256;lane+=step)count+=lane_count(team,lane);
  return count;
}
static void event(int family,unsigned team,unsigned lane,unsigned index,unsigned slot) {
  need(family==active_family&&index<unsigned(active_n),"real reachable index");
  need(seen[index]++==0,"every logical i exactly once, no lane0 duplication");
  unsigned expected=family==0?index%256:family==1?index%32:
      family==2||family==5?active_offset:family==3?lane:index%32;
  need(slot==expected,"atomic destination index");
  if(family>=3)need(team<teams&&lane<256&&index%(teams*256)==team*256+lane,"full source team/lane/grid-stride mapping");
  ++events;
}
static void prod_sample(int family,unsigned team,unsigned slot,long double value) {
  need(family==active_family&&team<teams&&slot<width,"scratch shape and team");
  need(value==scratch_count(team,slot),"independent closed-form per-team scratch count");
  shared[team*width+slot]=value;
}
static void source_sample(int family,unsigned team,unsigned slot,long double value) {
  need(family==active_family&&value==shared[team*width+slot],"literal CUDA CPU scratch exact");
}
static void prepare(int family,int n,int offset) {
  active_family=family;active_n=n;active_offset=offset;
  teams=n<=0?0:(n<256?1:n/256);width=family==4?32:256;
  seen.assign(n,0);shared.assign(size_t(teams)*width,-1);
}
static void coverage() {
  for(int i=0;i<active_n;++i)need(seen[i]==1,"no omitted logical point");
  if(active_family>=3)for(long double v:shared)need(v>=0,"no omitted scratch lane/team");
}
#define ATOMIC_EVENT(f,t,l,i,s) event(f,t,l,i,s)
#define ATOMIC_SHARED_RESULT(f,t,p,c) do { for(unsigned q=0;q<unsigned(c);++q) prod_sample(f,t,q,(long double)(p)[q]); } while(0)
#define main atomic_driver
#include "main.cpp"
#undef main
#include "source_cpu.h"

static void check_double() {
  const int lengths[]={0,1,31,32,255,256,257,511,512,513,1025,1548288};
  for(int n:lengths)for(int family=0;family<6;++family)for(int offset:{0,255}) {
    double a[1026],b[1026],initial[1026];
    for(int j=0;j<1026;++j)a[j]=b[j]=initial[j]=(double)(j%1024+1);
    int repetitions=n==1548288?1:3;
    for(int r=0;r<repetitions;++r) {
      prepare(family,n,offset);
      switch(family) {
        case 0:BlockRangeAtomicOnGlobalMem(a+1,n);source_cpu::BlockRangeAtomicOnGlobalMem(b+1,n);break;
        case 1:WarpRangeAtomicOnGlobalMem(a+1,n);source_cpu::WarpRangeAtomicOnGlobalMem(b+1,n);break;
        case 2:SingleRangeAtomicOnGlobalMem(a+1,offset,n);source_cpu::SingleRangeAtomicOnGlobalMem(b+1,offset,n);break;
        case 3:BlockRangeAtomicOnSharedMem(a+1,n);source_cpu::BlockRangeAtomicOnSharedMem(b+1,n);break;
        case 4:WarpRangeAtomicOnSharedMem(a+1,n);source_cpu::WarpRangeAtomicOnSharedMem(b+1,n);break;
        case 5:SingleRangeAtomicOnSharedMem(a+1,offset,n);source_cpu::SingleRangeAtomicOnSharedMem(b+1,offset,n);break;
      }
      coverage();need(memcmp(a,b,sizeof(a))==0,"all actual source CPU output bytes and guards exact");
    }
    for(unsigned j=0;j<1024;++j) {
      uint64_t count=family<2?global_count(family,n,repetitions,j):
        family==2&&j==unsigned(offset)?uint64_t(n)*repetitions:0;
      need((long double)a[j+1]==expected_increment(initial[j+1],count,0),"independent total count/precision output");
    }
    need(a[0]==initial[0]&&a[1025]==initial[1025],"array guard sentinels");
  }
  for(int variant=0;variant<4;++variant) {
    double a[1024],b[1024],initial[1024];
    for(int j=0;j<1024;++j) {
      long double start=9007199254740988.L + (j%8);
      if(0==1)start=INT_MAX-2; // Do not invoke source signed-overflow UB.
      a[j]=b[j]=initial[j]=(double)start;
    }
    int n=0==1?2:17;
    int family=variant%3,offset=31;
    prepare(family,n,offset);
    if(family==0){BlockRangeAtomicOnGlobalMem(a,n);source_cpu::BlockRangeAtomicOnGlobalMem(b,n);}
    if(family==1){WarpRangeAtomicOnGlobalMem(a,n);source_cpu::WarpRangeAtomicOnGlobalMem(b,n);}
    if(family==2){SingleRangeAtomicOnGlobalMem(a,offset,n);source_cpu::SingleRangeAtomicOnGlobalMem(b,offset,n);}
    coverage();need(memcmp(a,b,sizeof(a))==0,"source CPU exact mantissa/int-boundary outputs");
    for(unsigned j=0;j<1024;++j) {
      uint64_t count=family==2?(j==unsigned(offset)?n:0):global_count(family,n,1,j);
      need((long double)a[j]==expected_increment(initial[j],count,0),"independent IEEE ties-even plateau/int overflow bound");
    }
  }
}

static void check_int() {
  const int lengths[]={0,1,31,32,255,256,257,511,512,513,1025,1548288};
  for(int n:lengths)for(int family=0;family<6;++family)for(int offset:{0,255}) {
    int a[1026],b[1026],initial[1026];
    for(int j=0;j<1026;++j)a[j]=b[j]=initial[j]=(int)(j%1024+1);
    int repetitions=n==1548288?1:3;
    for(int r=0;r<repetitions;++r) {
      prepare(family,n,offset);
      switch(family) {
        case 0:BlockRangeAtomicOnGlobalMem(a+1,n);source_cpu::BlockRangeAtomicOnGlobalMem(b+1,n);break;
        case 1:WarpRangeAtomicOnGlobalMem(a+1,n);source_cpu::WarpRangeAtomicOnGlobalMem(b+1,n);break;
        case 2:SingleRangeAtomicOnGlobalMem(a+1,offset,n);source_cpu::SingleRangeAtomicOnGlobalMem(b+1,offset,n);break;
        case 3:BlockRangeAtomicOnSharedMem(a+1,n);source_cpu::BlockRangeAtomicOnSharedMem(b+1,n);break;
        case 4:WarpRangeAtomicOnSharedMem(a+1,n);source_cpu::WarpRangeAtomicOnSharedMem(b+1,n);break;
        case 5:SingleRangeAtomicOnSharedMem(a+1,offset,n);source_cpu::SingleRangeAtomicOnSharedMem(b+1,offset,n);break;
      }
      coverage();need(memcmp(a,b,sizeof(a))==0,"all actual source CPU output bytes and guards exact");
    }
    for(unsigned j=0;j<1024;++j) {
      uint64_t count=family<2?global_count(family,n,repetitions,j):
        family==2&&j==unsigned(offset)?uint64_t(n)*repetitions:0;
      need((long double)a[j+1]==expected_increment(initial[j+1],count,1),"independent total count/precision output");
    }
    need(a[0]==initial[0]&&a[1025]==initial[1025],"array guard sentinels");
  }
  for(int variant=0;variant<4;++variant) {
    int a[1024],b[1024],initial[1024];
    for(int j=0;j<1024;++j) {
      long double start=2147483645.L + (j%8);
      if(1==1)start=INT_MAX-2; // Do not invoke source signed-overflow UB.
      a[j]=b[j]=initial[j]=(int)start;
    }
    int n=1==1?2:17;
    int family=variant%3,offset=31;
    prepare(family,n,offset);
    if(family==0){BlockRangeAtomicOnGlobalMem(a,n);source_cpu::BlockRangeAtomicOnGlobalMem(b,n);}
    if(family==1){WarpRangeAtomicOnGlobalMem(a,n);source_cpu::WarpRangeAtomicOnGlobalMem(b,n);}
    if(family==2){SingleRangeAtomicOnGlobalMem(a,offset,n);source_cpu::SingleRangeAtomicOnGlobalMem(b,offset,n);}
    coverage();need(memcmp(a,b,sizeof(a))==0,"source CPU exact mantissa/int-boundary outputs");
    for(unsigned j=0;j<1024;++j) {
      uint64_t count=family==2?(j==unsigned(offset)?n:0):global_count(family,n,1,j);
      need((long double)a[j]==expected_increment(initial[j],count,1),"independent IEEE ties-even plateau/int overflow bound");
    }
  }
}

static void check_float() {
  const int lengths[]={0,1,31,32,255,256,257,511,512,513,1025,1548288};
  for(int n:lengths)for(int family=0;family<6;++family)for(int offset:{0,255}) {
    float a[1026],b[1026],initial[1026];
    for(int j=0;j<1026;++j)a[j]=b[j]=initial[j]=(float)(j%1024+1);
    int repetitions=n==1548288?1:3;
    for(int r=0;r<repetitions;++r) {
      prepare(family,n,offset);
      switch(family) {
        case 0:BlockRangeAtomicOnGlobalMem(a+1,n);source_cpu::BlockRangeAtomicOnGlobalMem(b+1,n);break;
        case 1:WarpRangeAtomicOnGlobalMem(a+1,n);source_cpu::WarpRangeAtomicOnGlobalMem(b+1,n);break;
        case 2:SingleRangeAtomicOnGlobalMem(a+1,offset,n);source_cpu::SingleRangeAtomicOnGlobalMem(b+1,offset,n);break;
        case 3:BlockRangeAtomicOnSharedMem(a+1,n);source_cpu::BlockRangeAtomicOnSharedMem(b+1,n);break;
        case 4:WarpRangeAtomicOnSharedMem(a+1,n);source_cpu::WarpRangeAtomicOnSharedMem(b+1,n);break;
        case 5:SingleRangeAtomicOnSharedMem(a+1,offset,n);source_cpu::SingleRangeAtomicOnSharedMem(b+1,offset,n);break;
      }
      coverage();need(memcmp(a,b,sizeof(a))==0,"all actual source CPU output bytes and guards exact");
    }
    for(unsigned j=0;j<1024;++j) {
      uint64_t count=family<2?global_count(family,n,repetitions,j):
        family==2&&j==unsigned(offset)?uint64_t(n)*repetitions:0;
      need((long double)a[j+1]==expected_increment(initial[j+1],count,2),"independent total count/precision output");
    }
    need(a[0]==initial[0]&&a[1025]==initial[1025],"array guard sentinels");
  }
  for(int variant=0;variant<4;++variant) {
    float a[1024],b[1024],initial[1024];
    for(int j=0;j<1024;++j) {
      long double start=16777212.L + (j%8);
      if(2==1)start=INT_MAX-2; // Do not invoke source signed-overflow UB.
      a[j]=b[j]=initial[j]=(float)start;
    }
    int n=2==1?2:17;
    int family=variant%3,offset=31;
    prepare(family,n,offset);
    if(family==0){BlockRangeAtomicOnGlobalMem(a,n);source_cpu::BlockRangeAtomicOnGlobalMem(b,n);}
    if(family==1){WarpRangeAtomicOnGlobalMem(a,n);source_cpu::WarpRangeAtomicOnGlobalMem(b,n);}
    if(family==2){SingleRangeAtomicOnGlobalMem(a,offset,n);source_cpu::SingleRangeAtomicOnGlobalMem(b,offset,n);}
    coverage();need(memcmp(a,b,sizeof(a))==0,"source CPU exact mantissa/int-boundary outputs");
    for(unsigned j=0;j<1024;++j) {
      uint64_t count=family==2?(j==unsigned(offset)?n:0):global_count(family,n,1,j);
      need((long double)a[j]==expected_increment(initial[j],count,2),"independent IEEE ties-even plateau/int overflow bound");
    }
  }
}

int main() {
  need(sizeof(int)==4&&sizeof(float)==4&&sizeof(double)==8,"source scalar widths");
  check_double();check_int();check_float();
  need(expected_increment(16777216.L,50000000,2)==16777216.L,"FP32 source plateau, not mathematical unrounded count");
  need(expected_increment(16777218.L,9,2)==16777220.L,"FP32 odd-ulp tie advances then stalls");
  printf("PASS %llu source/independent/count/rounding/guard checks; %llu real scalar updates observed (all6048teams256lanes included)\n",
    (unsigned long long)checks,(unsigned long long)events);
}
