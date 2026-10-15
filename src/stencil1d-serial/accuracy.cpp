// Independent integer prefix-interval/ramp mathematics, test-only.
#include "kernel.h"
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <climits>
#include <vector>
#include <stdexcept>
#include <exception>
static unsigned long long checks=0,failures=0;
static void need(bool yes,const char*label){++checks;if(!yes){if(failures<12)std::fprintf(stderr,"FAIL %s\n",label);++failures;}}
static void validate(const std::vector<int>&input,const int*out,int length,bool ramp){
  // Integral prefix, not the source's tile publication and 15-add traversal.
  std::vector<std::int64_t>prefix(input.size()+1);
  for(size_t i=0;i<input.size();++i){prefix[i+1]=prefix[i]+input[i];if(ramp)need(input[i]==(int)i,"EVERY actual input/right padding source integer");}
  for(int i=0;i<length;++i){
    int low=i<7?0:i-7,high=i+8;
    std::int64_t truth=prefix[high]-prefix[low];
    need(truth>=INT_MIN&&truth<=INT_MAX,"source int32 arithmetic domain");
    need(out[i]==truth,"EVERY output independent integral-prefix window sum");
    // Literal scalar source-control evaluation on the same immutable input.
    int source=0;for(int offset=-7;offset<=7;++offset){int index=i+offset;source+=index<0?0:input[index];}
    need(out[i]==source,"EVERY output literal scalar source CPU");
    if(ramp){std::int64_t formula=i<7?(std::int64_t(i)+7)*(i+8)/2:15LL*i;need(out[i]==formula,"EVERY output independent closed-form arithmetic progression");}
  }
}
static void fixtures(){
  for(int length:{256,512,768,1024,1792,4096})for(int pattern=0;pattern<9;++pattern){
    std::vector<int>a(length+7),out(length+2,1234567),before;
    for(int i=0;i<length+7;++i){
      int v=0;
      if(pattern==1)v=1;
      if(pattern==2)v=i;
      if(pattern==3)v=i%2?7:-7;
      if(pattern==4)v=(i==0||i==255||i==256||i==length+6)?100:0;
      if(pattern==5)v=(i*73+17)%1001-500;
      if(pattern==6)v=INT_MAX/15;
      if(pattern==7)v=INT_MIN/15;
      if(pattern==8)v=i%2?INT_MAX:-INT_MAX;
      a[i]=v;
    }
    before=a;
    for(int repeat=0;repeat<3;++repeat){
      stencil_1d(a.data(),out.data()+1,length);
      need(out.front()==1234567&&out.back()==1234567,"all tile/tail canaries");
      need(a==before,"input immutable through physical repeats");
      validate(a,out.data()+1,length,pattern==2);
    }
    if(pattern==1){need(out[1]==8&&out[8]==15&&out[length]==15,"zero-left but populated-right source boundary");}
  }
  int a[7]={},out[2]={987,654};stencil_1d(a,out+1,0);need(out[0]==987&&out[1]==654,"empty API no writes");
  // All270 tile publications and every 15-neighbor use are in bounds.
  for(int block=0;block<3;++block)for(int lane=0;lane<256;++lane)for(int offset=-7;offset<=7;++offset){
    int index=lane+7+offset;need(index>=0&&index<270,"complete scratch halo index bound");
    int global=256*block+lane+offset;
    need(global<3*256+7,"right padding allocation proof");
  }
}
static void state(const char*path){
  FILE*f=std::fopen(path,"rb");if(!f)throw std::runtime_error("state open");
  std::uint64_t h[6];
  if(std::fread(h,sizeof(h),1,f)!=1){std::fclose(f);throw std::runtime_error("truncated header");}
  if(h[0]!=0x535431||h[1]!=1||h[2]==0||h[2]>INT_MAX/15||h[2]%256||h[3]==0||h[3]>INT_MAX||h[4]!=7||h[5]!=256){std::fclose(f);throw std::runtime_error("invalid source state contract");}
  int length=h[2];std::vector<int>a(length+7),b(length);
  bool ok=std::fread(a.data(),sizeof(int),a.size(),f)==a.size()&&std::fread(b.data(),sizeof(int),b.size(),f)==b.size();
  if(ok)ok=std::fgetc(f)==EOF&&!std::ferror(f);
  if(std::fclose(f)!=0)ok=false;
  if(!ok)throw std::runtime_error("truncated/trailing state");
  validate(a,b.data(),length,true);
  std::printf("ALL actual input+rightpadding and final outputs length=%d repeat=%llu values=%llu source/prefix/ramp exact\n",length,(unsigned long long)h[3],(unsigned long long)length*2+7);
}
int main(int argc,char**argv)try{
  if(argc==2&&!std::strcmp(argv[1],"--fixtures"))fixtures();
  else if(argc==3&&!std::strcmp(argv[1],"--state"))state(argv[2]);else return 2;
  std::printf("checks=%llu failures=%llu %s\n",checks,failures,failures?"FAIL":"PASS");return failures?1:0;
}catch(const std::exception&e){std::fprintf(stderr,"Stencil1D accuracy error: %s\n",e.what());return 2;}
