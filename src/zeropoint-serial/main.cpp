#include "functions.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cerrno>
#include <climits>
#include <limits>
#include <cfenv>
#include <random>
bool capture(int,int,const float*,const float*,const float*,const int32_t*,const float*,const int32_t*);
static bool positive(const char*s,int&value){
 errno=0;char*end=nullptr;long x=std::strtol(s,&end,10);
 if(errno||!s[0]||*end||x<=0||x>INT_MAX)return false;
 value=int(x);return true;
}
int main(int argc,char**argv){
 int size=0,repeat=0;
 if(argc!=3||!positive(argv[1],size)||!positive(argv[2],repeat)){
  std::fprintf(stderr,"Usage: %s <number of min/max values> <repeat> (positive integers)\n",argv[0]);return 1;
 }
 static_assert(sizeof(float)==4&&sizeof(int32_t)==4&&std::numeric_limits<float>::is_iec559,"Source FP32/int32 ABI");
 if(std::fegetround()!=FE_TONEAREST){std::fprintf(stderr,"Requires original default RNE rounding mode\n");return 1;}
 size_t bytes=size_t(size)*sizeof(float);
 float*scale=static_cast<float*>(std::malloc(bytes));
 float*scale_ref=static_cast<float*>(std::malloc(bytes));
 int32_t*zp=static_cast<int32_t*>(std::malloc(bytes));
 int32_t*zp_ref=static_cast<int32_t*>(std::malloc(bytes));
 float*min=static_cast<float*>(std::malloc(bytes));
 float*max=static_cast<float*>(std::malloc(bytes));
 if(!scale||!scale_ref||!zp||!zp_ref||!min||!max){
  std::free(scale);std::free(scale_ref);std::free(zp);std::free(zp_ref);std::free(min);std::free(max);
  std::fprintf(stderr,"Allocation failed\n");return 1;
 }
 std::default_random_engine g(123);
 std::uniform_real_distribution<float>distr(-1.f,1.f);
 for(int i=0;i<size;++i){min[i]=distr(g);max[i]=distr(g);}
 reference(min,max,-127,127,size,true,scale_ref,zp_ref);
 auto start=std::chrono::steady_clock::now();
 for(int i=0;i<repeat;++i)zero_point(min,max,-127,127,size,true,scale,zp);
 auto end=std::chrono::steady_clock::now();
 auto time=std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
 std::printf("Average execution time of zero-point kernel: %f (us)\n",(time*1e-3f)/repeat);
 bool ok=true;
 for(int i=0;i<size;++i){
  // Preserve the ORIGINAL one-sided scale predicate, not fabs or a new tolerance.
  if(zp[i]!=zp_ref[i]||scale[i]-scale_ref[i]>1e-3f){ok=false;break;}
 }
 bool io=capture(size,repeat,min,max,scale,zp,scale_ref,zp_ref);
 std::printf("%s\n",ok?"PASS":"FAIL");
 std::free(zp);std::free(scale);std::free(zp_ref);std::free(scale_ref);std::free(min);std::free(max);
 return ok&&io?0:1;
}
