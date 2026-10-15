// Tests only. Literal source CPU control and a separate interval/rank oracle.
#include "../kernels.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>
static void need(bool ok,const char *why){if(!ok){fprintf(stderr,"FAIL: %s\n",why);exit(1);}}
// Original source branch/OR/sentinel control, not called independent math.
static size_t source_one(int method,const double *a,double z,size_t n) {
  if(method==1) {
    size_t low=0,high=n;
    while(high-low>1){size_t mid=low+(high-low)/2;if(z<a[mid])high=mid;else low=mid;}
    return low;
  }
  unsigned bits=0;while(n>>bits)++bits;
  size_t k=1ULL<<(bits-1),idx=(a[k]<=z)?k:0;
  while(k>>=1) {
    size_t r=idx|k;
    if(method==2){if(r<n&&z>=a[r])idx=r;}
    else {size_t w=r<n?r:n;if(z>=a[w])idx=r;}
  }
  return idx;
}
static void call_float(int method,const float *a,const float *z,size_t *r,size_t count,size_t n) {
  switch(method){case 1:kernel_BS<float>(a,z,r,count,n);break;case 2:kernel_BS2<float>(a,z,r,count,n);break;case 3:kernel_BS3<float>(a,z,r,count,n);break;case 4:kernel_BS4<float>(a,z,r,count,n);break;default:need(false,"method");}
}
static void call_double(int method,const double *a,const double *z,size_t *r,size_t count,size_t n) {
  switch(method){case 1:kernel_BS<double>(a,z,r,count,n);break;case 2:kernel_BS2<double>(a,z,r,count,n);break;case 3:kernel_BS3<double>(a,z,r,count,n);break;case 4:kernel_BS4<double>(a,z,r,count,n);break;default:need(false,"method");}
}
static uint64_t points=0,valid_points=0,arrays=0;
static void cases(const std::vector<double> &input,const std::vector<double> &query) {
  ++arrays;size_t n=input.size()-1;
  for(int type=0;type<2;++type) {
    std::vector<float>af(input.begin(),input.end()),zf(query.begin(),query.end());
    std::vector<double>a=input,z=query;
    if(type==0){a.assign(af.begin(),af.end());z.assign(zf.begin(),zf.end());}
    for(int method=1;method<=4;++method) {
      std::vector<size_t>r(query.size()+2,SIZE_MAX);
      if(type==0)call_float(method,af.data(),zf.data(),r.data(),query.size(),n);
      else call_double(method,a.data(),z.data(),r.data(),query.size(),n);
      need(r[query.size()]==SIZE_MAX&&r.back()==SIZE_MAX,"query tail canaries");
      for(size_t j=0;j<query.size();++j) {
        ++points;need(r[j]==source_one(method,a.data(),z[j],n),"all source branch semantics exact");
        if(z[j]>=a[0]&&z[j]<a[n]) {
          // Independent exhaustive interval definition, not binary search.
          size_t rank=SIZE_MAX;
          for(size_t k=0;k<n;++k)if(a[k]<=z[j]&&z[j]<a[k+1])rank=k;
          need(rank!=SIZE_MAX&&r[j]==rank,"independent rightmost interval/duplicates");
          need(r[j]<n&&a[r[j]]<=z[j]&&z[j]<a[r[j]+1],"source interval invariant");++valid_points;
        }
      }
    }
  }
}
static void enumerate(std::vector<double> &a,size_t index,int minimum) {
  if(index==a.size()) {
    std::vector<double>q={-INFINITY,INFINITY,NAN};
    for(int k=-1;k<=9;++k)q.push_back(k*.5);
    cases(a,q);return;
  }
  for(int value=minimum;value<=3;++value){a[index]=value;enumerate(a,index+1,value);}
}
static void fixtures() {
  need(sizeof(size_t)==8&&sizeof(float)==4&&sizeof(double)==8,"source ABI");
  for(size_t count=2;count<=7;++count){std::vector<double>a(count);enumerate(a,0,0);}
  for(size_t n: {1,2,3,4,7,8,9,15,16,17,31,32,33}) {
    std::vector<double>a(n+1);for(size_t k=0;k<=n;++k)a[k]=k*2;
    std::vector<double>q={-1,0,1,(double)(2*n)-.5,(double)(2*n),(double)(2*n)+1};
    for(double v:a){q.push_back(std::nextafter(v,-INFINITY));q.push_back(v);q.push_back(std::nextafter(v,INFINITY));}
    cases(a,q);
  }
  cases({0,1,1,1,2},{0,.5,1,1.5,2});
  cases({16777214.,16777215.,16777216.,16777216.,16777218.},{16777215.,16777216.,16777217.});
  // Known source out-of-domain differences, not standardized lower_bound.
  double a[3]={0,1,2},z=2;size_t r[4];
  for(int m=1;m<=4;++m)call_double(m,a,&z,&r[m-1],1,2);
  need(r[0]==1&&r[1]==2&&r[2]==3&&r[3]==3,"sentinel query distinct source behavior");
  z=NAN;for(int m=1;m<=4;++m)call_double(m,a,&z,&r[m-1],1,2);
  need(r[0]==1&&r[1]==0&&r[2]==0&&r[3]==0,"NaN source branches not normalized");
  for(size_t count: {0,1,255,256,257,513}) {
    std::vector<double>q(count);for(size_t k=0;k<count;++k)q[k]=k%2;cases({0,1,2},q);
  }
  printf("{\"fixtures\":\"PASS\",\"arrays\":%llu,\"source_point_method_type_checks\":%llu,\"independent_valid_interval_checks\":%llu,\"float_double\":true,\"duplicates_ties_sentinel_nan_tail\":true}\n",(unsigned long long)arrays,(unsigned long long)points,(unsigned long long)valid_points);
}
struct InputRng {
  uint32_t word[31];int front=3,rear=0;
  InputRng(){word[0]=2;for(int k=1;k<31;++k)word[k]=(uint64_t)16807*word[k-1]%2147483647;for(int k=0;k<310;++k)next();}
  uint32_t next(){word[front]+=word[rear];uint32_t r=word[front]>>1;front=(front+1)%31;rear=(rear+1)%31;return r;}
};
static FILE *frame(const char *dir,unsigned phase,size_t size,unsigned repeat,size_t width) {
  char name[4096];need(snprintf(name,sizeof name,"%s/state-%u.bin",dir,phase)<(int)sizeof name,"path");
  FILE *f=fopen(name,"rb");need(f,"open frame");uint64_t h[8],expected[8]={0x42533131,1,phase,size,2*size,repeat,width,8};
  need(fread(h,sizeof h,1,f)==1&&!memcmp(h,expected,sizeof h),"frame schema/method/shapes/reps/types");return f;
}
static void close_frame(FILE *f){need(fgetc(f)==EOF&&!ferror(f),"frame exact bytes");need(fclose(f)==0,"frame close");}
int main(int argc,char **argv) {
  if(argc==2&&!strcmp(argv[1],"--fixtures")){fixtures();return 0;}
  if(argc==3&&!strcmp(argv[1],"--guard")) {
    float a[2]={0,1},z=0;size_t r;int k=atoi(argv[2]);
    kernel_BS4<float>(k==0?nullptr:a,k==1?nullptr:&z,k==2?nullptr:&r,1,k==3?0:k==4?SIZE_MAX:1);return 2;
  }
  if(argc!=5){fprintf(stderr,"usage accuracy --fixtures | dir size repeat width\n");return 2;}
  size_t size=strtoull(argv[2],nullptr,10),count=2*size,n=size-1;unsigned repeat=strtoul(argv[3],nullptr,10);size_t width=strtoul(argv[4],nullptr,10);need(size>=2&&size<=1073741823&&repeat&&(width==4||width==8),"validator args");
  std::vector<double>a(size),z(count);FILE *f=frame(argv[1],0,size,repeat,width);InputRng rng;
  if(width==4) {
    std::vector<float>aa(size),zz(count);need(fread(aa.data(),4,size,f)==size&&fread(zz.data(),4,count,f)==count,"all float inputs");
    for(size_t k=0;k<size;++k){float expected=(float)k;need(!memcmp(&aa[k],&expected,4),"all actual sorted input bits");a[k]=aa[k];}
    for(size_t k=0;k<count;++k){float expected=(float)(rng.next()%n);need(!memcmp(&zz[k],&expected,4),"all independent glibc query RNG bits");z[k]=zz[k];}
  } else {
    need(fread(a.data(),8,size,f)==size&&fread(z.data(),8,count,f)==count,"all double inputs");
    for(size_t k=0;k<size;++k)need(a[k]==(double)k,"all actual double sorted inputs");
    for(size_t k=0;k<count;++k)need(z[k]==(double)(rng.next()%n),"all independent double RNG inputs");
  }
  close_frame(f);
  // Prove the native identity-table property before using its independent
  // rank solution. This fast oracle is TEST-ONLY, never production search.
  for(size_t k=0;k<size;++k)need(a[k]==(double)k,"identity table exact representability");
  std::vector<size_t>chunk(65536);uint64_t checked=0;
  for(unsigned method=1;method<=4;++method) {
    f=frame(argv[1],method,size,repeat,width);size_t start=0;
    while(start<count) {
      size_t take=std::min(chunk.size(),count-start);need(fread(chunk.data(),8,take,f)==take,"complete actual result values");
      for(size_t j=0;j<take;++j) {
        double key=z[start+j];size_t result=chunk[j];
        need(result==source_one(method,a.data(),key,n),"all actual source CPU method exact");
        need(key>=0&&key<(double)n&&key==floor(key),"native independent oracle domain");
        need(result==(size_t)key,"independent native identity rank");
        need(result<n&&a[result]<=key&&key<a[result+1],"all native source interval invariants");++checked;
      }
      start+=take;
    }
    close_frame(f);
  }
  f=frame(argv[1],5,size,repeat,width);size_t left=count;
  while(left){size_t take=std::min(chunk.size(),left);need(fread(chunk.data(),8,take,f)==take,"actual final DEBUG clear payload");for(size_t j=0;j<take;++j)need(chunk[j]==0xFFFFFFFF,"source final DEBUG clear");left-=take;}
  close_frame(f);
  printf("{\"validation\":\"PASS\",\"a_size\":%zu,\"query_count\":%zu,\"repetitions_each_method\":%u,\"width\":%zu,\"all_four_actual_result_values\":%llu,\"final_debug_clear_values\":%zu,\"source_exact\":true,\"independent_rank_and_invariants_exact\":true,\"rng_raw_draws\":%zu}\n",size,count,repeat,width,(unsigned long long)checked,count,count);
}
