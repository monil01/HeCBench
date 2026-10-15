#include "kernels.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>
static unsigned long long checks=0, failures=0;
static void require(bool good,const char* what) {
  ++checks; if(!good && ++failures<=10)std::printf("FAIL %s\n",what);
}

static void test_fp64() {
 for(int bs:{64,128,256,512,1024})for(int count:{1,2,3})for(int width:{3,5,7,9})for(int mode:{0,1,2}) {
  int N=bs*count, r=width/2;
  std::vector<double> in(N),out(N);
  double mask[10];
  for(int j=0;j<10;++j)mask[j]=mode==0?1:static_cast<double>(j%5-2);
  for(int k=0;k<N;++k) {
    if(mode==0)in[k]=1;
    else if(mode==1)in[k]=0;
    else in[k]=static_cast<double>(float(k*17%29-14)/4);
  }
  if(mode==1)for(int k:{0,1,r,bs-1,bs,bs+1,N-1})if(k>=0&&k<N)in[k]=static_cast<double>(k%7+1);
  // Independent scatter: input k contributes to output k+r-j.
  std::vector<long double> expected(N,0);
  for(int k=0;k<N;++k)for(int j=0;j<width;++j) {
    int destination=k+r-j;
    if(destination>=0&&destination<N)expected[destination]+=(long double)in[k]*mask[j];
  }
  for(int family=0;family<3;++family) {
    std::fill(out.begin(),out.end(),static_cast<double>(30000));
    unsigned long long before=physical_calls[family];
    switch(bs) {
     case 64:
       if(family==0)conv1d<double,64>(mask,in.data(),out.data(),N,width);
       if(family==1)conv1d_tiled<double,64>(mask,in.data(),out.data(),N,width);
       if(family==2)conv1d_tiled_caching<double,64>(mask,in.data(),out.data(),N,width);
       break;
     case 128:
       if(family==0)conv1d<double,128>(mask,in.data(),out.data(),N,width);
       if(family==1)conv1d_tiled<double,128>(mask,in.data(),out.data(),N,width);
       if(family==2)conv1d_tiled_caching<double,128>(mask,in.data(),out.data(),N,width);
       break;
     case 256:
       if(family==0)conv1d<double,256>(mask,in.data(),out.data(),N,width);
       if(family==1)conv1d_tiled<double,256>(mask,in.data(),out.data(),N,width);
       if(family==2)conv1d_tiled_caching<double,256>(mask,in.data(),out.data(),N,width);
       break;
     case 512:
       if(family==0)conv1d<double,512>(mask,in.data(),out.data(),N,width);
       if(family==1)conv1d_tiled<double,512>(mask,in.data(),out.data(),N,width);
       if(family==2)conv1d_tiled_caching<double,512>(mask,in.data(),out.data(),N,width);
       break;
     case 1024:
       if(family==0)conv1d<double,1024>(mask,in.data(),out.data(),N,width);
       if(family==1)conv1d_tiled<double,1024>(mask,in.data(),out.data(),N,width);
       if(family==2)conv1d_tiled_caching<double,1024>(mask,in.data(),out.data(),N,width);
       break;
    }
    require(physical_calls[family]-before==1,"actual full kernel invocation");
    for(int i=0;i<N;++i) {
      require(std::isfinite((long double)out[i])&&std::fabs((long double)out[i]-expected[i])<=1e-3L,"ALL scatter math/typed output");
      if(mode==0) {
        int valid=std::min(N,i+r+1)-std::max(0,i-r);
        require(out[i]==valid,"known constant boundary and full interior");
      }
    }
  }
 }
}

static void test_fp32() {
 for(int bs:{64,128,256,512,1024})for(int count:{1,2,3})for(int width:{3,5,7,9})for(int mode:{0,1,2}) {
  int N=bs*count, r=width/2;
  std::vector<float> in(N),out(N);
  float mask[10];
  for(int j=0;j<10;++j)mask[j]=mode==0?1:static_cast<float>(j%5-2);
  for(int k=0;k<N;++k) {
    if(mode==0)in[k]=1;
    else if(mode==1)in[k]=0;
    else in[k]=static_cast<float>(float(k*17%29-14)/4);
  }
  if(mode==1)for(int k:{0,1,r,bs-1,bs,bs+1,N-1})if(k>=0&&k<N)in[k]=static_cast<float>(k%7+1);
  // Independent scatter: input k contributes to output k+r-j.
  std::vector<long double> expected(N,0);
  for(int k=0;k<N;++k)for(int j=0;j<width;++j) {
    int destination=k+r-j;
    if(destination>=0&&destination<N)expected[destination]+=(long double)in[k]*mask[j];
  }
  for(int family=0;family<3;++family) {
    std::fill(out.begin(),out.end(),static_cast<float>(30000));
    unsigned long long before=physical_calls[family];
    switch(bs) {
     case 64:
       if(family==0)conv1d<float,64>(mask,in.data(),out.data(),N,width);
       if(family==1)conv1d_tiled<float,64>(mask,in.data(),out.data(),N,width);
       if(family==2)conv1d_tiled_caching<float,64>(mask,in.data(),out.data(),N,width);
       break;
     case 128:
       if(family==0)conv1d<float,128>(mask,in.data(),out.data(),N,width);
       if(family==1)conv1d_tiled<float,128>(mask,in.data(),out.data(),N,width);
       if(family==2)conv1d_tiled_caching<float,128>(mask,in.data(),out.data(),N,width);
       break;
     case 256:
       if(family==0)conv1d<float,256>(mask,in.data(),out.data(),N,width);
       if(family==1)conv1d_tiled<float,256>(mask,in.data(),out.data(),N,width);
       if(family==2)conv1d_tiled_caching<float,256>(mask,in.data(),out.data(),N,width);
       break;
     case 512:
       if(family==0)conv1d<float,512>(mask,in.data(),out.data(),N,width);
       if(family==1)conv1d_tiled<float,512>(mask,in.data(),out.data(),N,width);
       if(family==2)conv1d_tiled_caching<float,512>(mask,in.data(),out.data(),N,width);
       break;
     case 1024:
       if(family==0)conv1d<float,1024>(mask,in.data(),out.data(),N,width);
       if(family==1)conv1d_tiled<float,1024>(mask,in.data(),out.data(),N,width);
       if(family==2)conv1d_tiled_caching<float,1024>(mask,in.data(),out.data(),N,width);
       break;
    }
    require(physical_calls[family]-before==1,"actual full kernel invocation");
    for(int i=0;i<N;++i) {
      require(std::isfinite((long double)out[i])&&std::fabs((long double)out[i]-expected[i])<=1e-3L,"ALL scatter math/typed output");
      if(mode==0) {
        int valid=std::min(N,i+r+1)-std::max(0,i-r);
        require(out[i]==valid,"known constant boundary and full interior");
      }
    }
  }
 }
}

static void test_int16() {
 for(int bs:{64,128,256,512,1024})for(int count:{1,2,3})for(int width:{3,5,7,9})for(int mode:{0,1,2}) {
  int N=bs*count, r=width/2;
  std::vector<int16_t> in(N),out(N);
  int16_t mask[10];
  for(int j=0;j<10;++j)mask[j]=mode==0?1:static_cast<int16_t>(j%5-2);
  for(int k=0;k<N;++k) {
    if(mode==0)in[k]=1;
    else if(mode==1)in[k]=0;
    else in[k]=static_cast<int16_t>(float(k*17%29-14)/1);
  }
  if(mode==1)for(int k:{0,1,r,bs-1,bs,bs+1,N-1})if(k>=0&&k<N)in[k]=static_cast<int16_t>(k%7+1);
  // Independent scatter: input k contributes to output k+r-j.
  std::vector<long double> expected(N,0);
  for(int k=0;k<N;++k)for(int j=0;j<width;++j) {
    int destination=k+r-j;
    if(destination>=0&&destination<N)expected[destination]+=(long double)in[k]*mask[j];
  }
  for(int family=0;family<3;++family) {
    std::fill(out.begin(),out.end(),static_cast<int16_t>(30000));
    unsigned long long before=physical_calls[family];
    switch(bs) {
     case 64:
       if(family==0)conv1d<int16_t,64>(mask,in.data(),out.data(),N,width);
       if(family==1)conv1d_tiled<int16_t,64>(mask,in.data(),out.data(),N,width);
       if(family==2)conv1d_tiled_caching<int16_t,64>(mask,in.data(),out.data(),N,width);
       break;
     case 128:
       if(family==0)conv1d<int16_t,128>(mask,in.data(),out.data(),N,width);
       if(family==1)conv1d_tiled<int16_t,128>(mask,in.data(),out.data(),N,width);
       if(family==2)conv1d_tiled_caching<int16_t,128>(mask,in.data(),out.data(),N,width);
       break;
     case 256:
       if(family==0)conv1d<int16_t,256>(mask,in.data(),out.data(),N,width);
       if(family==1)conv1d_tiled<int16_t,256>(mask,in.data(),out.data(),N,width);
       if(family==2)conv1d_tiled_caching<int16_t,256>(mask,in.data(),out.data(),N,width);
       break;
     case 512:
       if(family==0)conv1d<int16_t,512>(mask,in.data(),out.data(),N,width);
       if(family==1)conv1d_tiled<int16_t,512>(mask,in.data(),out.data(),N,width);
       if(family==2)conv1d_tiled_caching<int16_t,512>(mask,in.data(),out.data(),N,width);
       break;
     case 1024:
       if(family==0)conv1d<int16_t,1024>(mask,in.data(),out.data(),N,width);
       if(family==1)conv1d_tiled<int16_t,1024>(mask,in.data(),out.data(),N,width);
       if(family==2)conv1d_tiled_caching<int16_t,1024>(mask,in.data(),out.data(),N,width);
       break;
    }
    require(physical_calls[family]-before==1,"actual full kernel invocation");
    for(int i=0;i<N;++i) {
      require(std::isfinite((long double)out[i])&&std::fabs((long double)out[i]-expected[i])<=1e-3L,"ALL scatter math/typed output");
      if(mode==0) {
        int valid=std::min(N,i+r+1)-std::max(0,i-r);
        require(out[i]==valid,"known constant boundary and full interior");
      }
    }
  }
 }
}
int main() {
 test_fp64();test_fp32();test_int16();
 std::printf("FIXTURES checks=%llu failures=%llu (all types/families/blocks; constants, asymmetric masks, impulses, tile/outer boundaries)\n",checks,failures);
 return failures?3:0;
}
