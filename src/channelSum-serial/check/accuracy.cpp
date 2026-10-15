#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <string>
#include "../kernels.h"
#define ref_nhwc literal_ref_nhwc
#define ref_nchw literal_ref_nchw
#define check literal_check
#include "../../channelSum-cuda/reference.h"
#undef ref_nhwc
#undef ref_nchw
#undef check
static uint64_t checks=0;
static void require(bool ok,const char* message) {
  ++checks;if(!ok){std::fprintf(stderr,"FAIL %s check=%llu\n",message,(unsigned long long)checks);std::exit(1);}
}
// Genuinely independent mathematical organization: scan physical storage once
// into value-frequency histograms for BOTH layouts; dot products with 0..255
// give exact nonmodular integer moments. Never call production for expectation.
static void histogram(int N,int C,int hw,const int* x,std::vector<uint64_t>& sum,std::vector<uint64_t>& square) {
  std::vector<uint64_t> counts(size_t(2*C)*256,0);
  const int numel=N*C*hw;
  for(int p=0;p<numel;++p) {
    unsigned value=unsigned(x[p]);require(value<256,"input byte domain");
    unsigned nhwc=unsigned(p%C),nchw=unsigned((p/hw)%C);
    ++counts[nhwc*256+value];++counts[(C+nchw)*256+value];
  }
  sum.assign(2*C,0);square.assign(2*C,0);
  for(int c=0;c<2*C;++c) {
    uint64_t count=0;
    for(uint64_t value=0;value<256;++value) {
      uint64_t frequency=counts[size_t(c)*256+value];count+=frequency;
      sum[c]+=frequency*value;square[c]+=frequency*value*value;
    }
    require(count==uint64_t(N)*hw,"histogram channel population");
    // Exact integer Cauchy/variance identity, separate from word projection.
    require(__uint128_t(N)*hw*square[c]>=__uint128_t(sum[c])*sum[c],"wide second moment inequality");
  }
}
static void one_fixture(int N,int C,int hw,int pattern,bool raw) {
  std::vector<int>x(size_t(N)*C*hw);
  for(size_t i=0;i<x.size();++i) {
    if(pattern==0)x[i]=0;
    else if(pattern==1)x[i]=255;
    else if(pattern==2)x[i]=int((i*73+i/7)%256);
    else x[i]=(i==0 || i==x.size()-1)?255:0;
  }
  std::vector<uint64_t> wide,square;histogram(N,C,hw,x.data(),wide,square);
  for(int layout=0;layout<2;++layout) {
    std::vector<int> sum(C,17),sq(C,19),r(C),rsq(C),literal(C),literal_sq(C);
    for(int repeat=0;repeat<3;++repeat) {
      if(layout==0)channel_sum_nhwc(N,C,hw,x.data(),sum.data(),sq.data());
      else channel_sum_nchw(N,C,hw,x.data(),sum.data(),sq.data());
    }
    if(layout==0)ref_nhwc(N,C,hw,x.data(),r.data(),rsq.data());
    else ref_nchw(N,C,hw,x.data(),r.data(),rsq.data());
    if(raw) {
      if(layout==0)literal_ref_nhwc<int>(N,C,hw,x.data(),literal.data(),literal_sq.data());
      else literal_ref_nchw<int>(N,C,hw,x.data(),literal.data(),literal_sq.data());
    }
    for(int c=0;c<C;++c) {
      uint32_t expected_sum=uint32_t(wide[layout*C+c]&UINT64_C(0xffffffff));
      uint32_t expected_sq=uint32_t(square[layout*C+c]&UINT64_C(0xffffffff));
      require(uint32_t(sum[c])==expected_sum,"independent projected sum");
      require(uint32_t(sq[c])==expected_sq,"independent projected square");
      require(sum[c]==r[c] && sq[c]==rsq[c],"source reference BOTH fields");
      if(raw)require(sum[c]==literal[c] && sq[c]==literal_sq[c],"unmodified upstream reference defined domain");
    }
  }
}
static void fixtures() {
  for(int N:{1,4,16,64})for(int C:{1,3,32})for(int hw:{1,3,17,65})for(int pattern=0;pattern<4;++pattern)
    one_fixture(N,C,hw,pattern,true);
  for(int C:{128,512})for(int hw:{1,129,256,257})one_fixture(4,C,hw,2,true);
  // Signed and unsigned overflow are separately reached, never raw signed UB.
  one_fixture(1,3,40000,1,false);one_fixture(1,3,80000,1,false);
  one_fixture(1,1,8500000,1,false);
  int a[]={0,INT_MIN,INT_MAX},same[]={1,INT_MIN,INT_MAX};
  require(check(3,a,same),"native difference1 allowed");same[0]=2;
  require(!check(3,a,same),"native difference2 rejected");
  require(!check(1,a+1,a+2),"native wide-difference guard");
  require(signed_word(0x80000000U)==INT_MIN && signed_word(0xffffffffU)==-1,"signed word defined decode");
  // Known integer moments rather than a tolerance comparison.
  require(UINT64_C(8500000)*255==UINT64_C(2167500000),"known wide sum beyond signed32");
  require(UINT64_C(8500000)*255*255==UINT64_C(552712500000),"known wide square many wraps");
  std::printf("PASS independent histogram/wide/ring/source/impulse/boundary/repeat fixtures checks=%llu\n",(unsigned long long)checks);
}
static void read_output(const char* dir,int N,int C,int W,int H,int repeat,const char* layout,std::vector<int>& sum,std::vector<int>& sq) {
  std::string path=std::string(dir)+"/N"+std::to_string(N)+"-C"+std::to_string(C)+"."+layout;
  FILE* f=std::fopen(path.c_str(),"rb");require(f!=nullptr,"actual output open");
  uint32_t h[6];require(std::fread(h,sizeof h,1,f)==1,"output complete header");
  require(h[0]==0x314f5343U && h[1]==unsigned(N) && h[2]==unsigned(C) && h[3]==unsigned(W) && h[4]==unsigned(H) && h[5]==unsigned(repeat),"output header identity");
  sum.resize(C);sq.resize(C);
  require(std::fread(sum.data(),C*4,1,f)==1 && std::fread(sq.data(),C*4,1,f)==1,"actual BOTH complete fields");
  require(std::fgetc(f)==EOF,"output no trailing bytes");require(std::fclose(f)==0,"output close");
}
static void actual(const char* dir,int W,int H,int repeat) {
  require(W>0 && H>0 && int64_t(W)*H<=INT_MAX/(64*512) && repeat>0,"actual shape guards");
  uint64_t words=0,inputs=0,overflow_signed=0,overflow_unsigned=0,max_square=0,max_sum=0;
  for(int N:{1,4,16,64})for(int C:{32,128,512}) {
    int count=N*C*W*H;
    std::string path=std::string(dir)+"/N"+std::to_string(N)+"-C"+std::to_string(C)+".input";
    FILE* f=std::fopen(path.c_str(),"rb");require(f!=nullptr,"input capture open");
    uint32_t h[7];require(std::fread(h,sizeof h,1,f)==1,"input header complete");
    require(h[0]==0x31495343U && h[1]==unsigned(N) && h[2]==unsigned(C) && h[3]==unsigned(W) && h[4]==unsigned(H) && h[5]==unsigned(repeat) && h[6]==unsigned(count),"input metadata identity");
    std::vector<int>x(count);unsigned char bytes[65536];std::srand(count);
    for(int start=0;start<count;) {
      int size=count-start;if(size>65536)size=65536;
      require(std::fread(bytes,size,1,f)==1,"all input bytes present");
      for(int i=0;i<size;++i) {
        int generated=std::rand()%256;require(generated==bytes[i],"source seed and every RNG draw");
        x[start+i]=bytes[i];
      }
      start+=size;
    }
    require(std::fgetc(f)==EOF,"input no trailing bytes");require(std::fclose(f)==0,"input close");inputs+=count;
    std::vector<uint64_t> wide,square;histogram(N,C,W*H,x.data(),wide,square);
    for(int layout=0;layout<2;++layout) {
      std::vector<int> sum,sq,r(C),rsq(C);
      read_output(dir,N,C,W,H,repeat,layout==0?"nhwc":"nchw",sum,sq);
      if(layout==0)ref_nhwc(N,C,W*H,x.data(),r.data(),rsq.data());
      else ref_nchw(N,C,W*H,x.data(),r.data(),rsq.data());
      for(int c=0;c<C;++c) {
        require(sum[c]==r[c] && sq[c]==rsq[c],"full actual source CPU BOTH fields");
        require(uint32_t(sum[c])==uint32_t(wide[layout*C+c]),"full actual independent sum word");
        require(uint32_t(sq[c])==uint32_t(square[layout*C+c]),"full actual independent square word");
        uint64_t v=square[layout*C+c],s=wide[layout*C+c];
        if(v>INT_MAX)++overflow_signed;
        if(v>UINT32_MAX)++overflow_unsigned;
        if(v>max_square)max_square=v;
        if(s>max_sum)max_sum=s;
        words+=2;
      }
    }
    std::printf("validated actual N=%d C=%d allinputs=%d bothlayouts/fields exact\n",N,C,count);std::fflush(stdout);
  }
  std::printf("PASS full actual sourceCPU + independent wide/histogram/ring math inputs=%llu output_words=%llu signed_square_overflow=%llu unsigned_square_wrap=%llu max_wide_sum=%llu max_wide_square=%llu checks=%llu\n",(unsigned long long)inputs,(unsigned long long)words,(unsigned long long)overflow_signed,(unsigned long long)overflow_unsigned,(unsigned long long)max_sum,(unsigned long long)max_square,(unsigned long long)checks);
  // Word agreement is not a claim that signed32 represents the unbounded sum.
}
int main(int argc,char** argv) {
  if(argc==1)fixtures();
  else if(argc==5)actual(argv[1],std::atoi(argv[2]),std::atoi(argv[3]),std::atoi(argv[4]));
  else return 1;
  return 0;
}
