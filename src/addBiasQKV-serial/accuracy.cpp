// Independent finite-lattice mathematics and separate original source control.
// Production conversions are NOT used by the mathematical oracle below.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>
#include "kernel.h"
#include "reference.h"
static uint64_t checks=0;
static void require(bool b){++checks;if(!b)throw std::runtime_error("accuracy criterion failed at check "+std::to_string(checks));}
static long double decode8(unsigned c) {
  if((c&127)==127) return std::numeric_limits<long double>::quiet_NaN();
  unsigned e=(c>>3)&15,q=c&7;
  long double v=e?std::ldexp((long double)(8+q),int(e)-10):std::ldexp((long double)q,-9);
  return c&128?-v:v;
}
static unsigned encode8(long double x) {
  unsigned sign=std::signbit(x)?128:0;
  if(!std::isfinite(x)) return sign|127;
  x=std::fabs(x);
  unsigned lo=0,hi=126;
  while(lo<hi){unsigned mid=(lo+hi)/2;if(decode8(mid)<x)lo=mid+1;else hi=mid;}
  if(lo && (x-decode8(lo-1)<decode8(lo)-x ||
     (x-decode8(lo-1)==decode8(lo)-x && ((lo-1)&1)==0))) --lo;
  return sign|lo;
}
static long double decode16(unsigned c) {
  unsigned e=(c>>7)&255,q=c&127;
  if(e==255) return q?std::numeric_limits<long double>::quiet_NaN():
    (c&32768?-std::numeric_limits<long double>::infinity():std::numeric_limits<long double>::infinity());
  long double v=e?std::ldexp((long double)(128+q),int(e)-134):std::ldexp((long double)q,-133);
  return c&32768?-v:v;
}
static unsigned encode16(long double x) {
  unsigned sign=std::signbit(x)?32768:0;
  if(!std::isfinite(x)) return sign|(std::isnan(x)?0x7fc0:0x7f80);
  long double a=std::fabs(x);if(a==0)return sign;
  int exponent;std::frexp(a,&exponent);
  int step=std::max(-133,exponent-8);
  long double q=std::nearbyint(std::ldexp(a,-step));
  long double rounded=std::ldexp(q,step);
  if(rounded==0)return sign;
  if(rounded>=std::ldexp(1.L,128))return sign|0x7f80;
  if(rounded<std::ldexp(1.L,-126))return sign|unsigned(std::ldexp(rounded,133));
  std::frexp(rounded,&exponent);
  unsigned e=unsigned(exponent+126);
  return sign|(e<<7)|unsigned(std::ldexp(rounded,8-exponent)-128);
}
static long double rounded(long double x){return decode16(encode16(x));}
static unsigned expected(unsigned src,unsigned bias,float is,float os) {
  long double v=rounded(decode8(src));
  v=rounded(v*rounded(is));v=rounded(v+decode16(bias));v=rounded(v*rounded(os));
  return encode8(v);
}
// Independent literal MT19937 recurrence, not std::mt19937 called twice.
struct MT {
  uint32_t s[624];unsigned n=624;
  MT(){s[0]=123;for(unsigned i=1;i<624;++i)s[i]=1812433253u*(s[i-1]^(s[i-1]>>30))+i;}
  uint32_t next(){
    if(n==624){for(unsigned i=0;i<624;++i){uint32_t y=(s[i]&0x80000000u)|(s[(i+1)%624]&0x7fffffffu);s[i]=s[(i+397)%624]^(y>>1)^((y&1)?0x9908b0dfu:0);}n=0;}
    uint32_t y=s[n++];y^=y>>11;y^=(y<<7)&0x9d2c5680u;y^=(y<<15)&0xefc60000u;return y^(y>>18);
  }
  float draw(){float u=float(next())/4294967296.f;if(u>=1.f)u=std::nextafter(1.f,0.f);return u*4.f-2.f;}
};
static void fixtures() {
  std::mt19937 standard(123);MT mt;
  for(int i=0;i<100000;++i)require(mt.next()==standard());
  for(unsigned c=0;c<256;++c){
    float v=ref::fp8_e4m3_to_f32(c,false);
    require(std::isnan(v)?std::isnan(decode8(c)):(long double)v==decode8(c));
    if((c&127)!=127)require(ref::f32_to_fp8_e4m3(v,false)==encode8(decode8(c)));
  }
  for(unsigned c=0;c<65536;++c) {
    float f=ref::bf16_to_f32(c);
    require(std::isnan(f)?std::isnan(decode16(c)):(long double)f==decode16(c));
    if(std::isfinite(f))require(ref::f32_to_bf16(f)==encode16((long double)f));
  }
  for(unsigned c=0;c<126;++c) {
    float midpoint=float((decode8(c)+decode8(c+1))/2);
    for(float v:{std::nextafter(midpoint,-INFINITY),midpoint,std::nextafter(midpoint,INFINITY),-midpoint})
      require(ref::f32_to_fp8_e4m3(v,false)==encode8(v));
  }
  const int shapes[][2]={{1,4},{3,12},{5,20},{12,64}};
  for(auto& shape:shapes){int heads=shape[0],size=shape[1],h=heads*size,m=3,n=m*3*h;
    std::vector<uint8_t> in(n),out(n+32,0xa5),cpu(n);std::vector<uint16_t> bias(3*h);
    for(int i=0;i<n;++i)in[i]=uint8_t((i*37+i/13)%126 | ((i%3)?0:128));
    for(int i=0;i<3*h;++i)bias[i]=uint16_t(encode16((i%73-36)/16.L));
    float is=.5f,os=1.25f;Work work;
    kernel(out.data()+16,in.data(),bias.data(),&is,&os,m,heads,size,work);
    addBiasQKV_reference(cpu.data(),in.data(),bias.data(),is,os,m,heads,size,h,false);
    std::vector<unsigned char> seen(n);
    for(int dst=0;dst<n;++dst){int w=dst/(3*h),d=dst%(3*h),head=d/(3*size),q=d/size%3,k=d%size;
      int src=w*3*h+q*h+head*size+k;require(++seen[src]==1);
      require((w*heads+head)*3*size+q*size+k==dst);
      require(out[16+dst]==cpu[dst]);require(out[16+dst]==expected(in[src],bias[src%(3*h)],is,os));
    }
    require(work.calls==1 && work.words==unsigned(n) && work.lanes==unsigned(n/4));
    for(int j=0;j<16;++j){require(out[j]==0xa5);require(out[n+16+j]==0xa5);}
  }
  for(float v:{-0.f,0.f,448.f,-448.f,500.f,-500.f,0.00001f,-0.00001f})
    require(ref::f32_to_fp8_e4m3(v,false)==encode8(v));
  std::puts("Independent lattice/RNE/coordinate/guard fixtures PASS");
}
static void read_bytes(std::istream& f,void* p,size_t n){if(!f.read((char*)p,n))throw std::runtime_error("truncated artifact");}
static void validate(const char* path) {
  std::ifstream f(path,std::ios::binary);if(!f)throw std::runtime_error("artifact open failed");
  uint64_t a[10];read_bytes(f,a,sizeof(a));
  require(a[0]==0x514b564249415331ULL && a[1]==1);
  require(a[2]>0 && a[2]<=8 && a[3]>0 && a[3]<=1024 && a[4]>0 && a[4]<=768 && a[5]>0 && a[5]<=192 && a[6]>0 && a[6]<=1000);
  int b=a[2],s=a[3],h=a[4],heads=a[5],repeat=a[6],m=b*s,n=m*3*h,size=h/heads;
  require(h%heads==0 && size%4==0 && 3*h/4<=1024);
  require(a[7]==2ULL*repeat && a[8]==a[7]*n/4 && a[9]==a[7]*n);
  float is,os;read_bytes(f,&is,4);read_bytes(f,&os,4);require(is==.5f && os==1.25f);
  float device_is,device_os;read_bytes(f,&device_is,4);read_bytes(f,&device_os,4);
  require(device_is==is && device_os==os);
  std::vector<uint8_t> src(n),device(n),warm(n),dout(n),out(n),cpu(n),control(n);
  std::vector<uint16_t> bias(3*h),dbias(3*h);
  read_bytes(f,src.data(),n);read_bytes(f,bias.data(),6*h);
  read_bytes(f,device.data(),n);read_bytes(f,dbias.data(),6*h);
  read_bytes(f,warm.data(),n);read_bytes(f,dout.data(),n);read_bytes(f,out.data(),n);read_bytes(f,cpu.data(),n);
  require(f.peek()==std::char_traits<char>::eof());
  MT mt;
  for(int i=0;i<n;++i){require(src[i]==encode8(mt.draw()));require(src[i]==device[i]);}
  for(int i=0;i<3*h;++i){require(bias[i]==encode16(mt.draw()));require(bias[i]==dbias[i]);}
  addBiasQKV_reference(control.data(),src.data(),bias.data(),is,os,m,heads,size,h,false);
  // Inverse output-coordinate traversal differs from both production geometry
  // and original CPU w,c,h,i traversal. Every actual output is checked.
  for(int dst=0;dst<n;++dst){int w=dst/(3*h),d=dst%(3*h),head=d/(3*size),q=d/size%3,k=d%size;
    int si=w*3*h+q*h+head*size+k,bi=q*h+head*size+k;
    require((si/(3*h))==w && si>=0 && si<n);
    require(out[dst]==expected(src[si],bias[bi],is,os));
    require(out[dst]==control[dst]);require(cpu[dst]==control[dst]);
    require(warm[dst]==out[dst]);require(dout[dst]==out[dst]);
  }
  std::printf("Full actual source/RNG/independent staged-rounding fields PASS n=%d repeat=%d\n",n,repeat);
}
static void full_diagnostic() {
  const int m=8192,h=768,heads=12,size=64,n=m*3*h;
  std::vector<uint8_t> src(n),out(n),cpu(n);std::vector<uint16_t> bias(3*h);
  std::mt19937 generator(123);std::uniform_real_distribution<float> dist(-2.f,2.f);
  MT mt;
  for(int i=0;i<n;++i){src[i]=ref::f32_to_fp8_e4m3(dist(generator),false);require(src[i]==encode8(mt.draw()));}
  for(int i=0;i<3*h;++i){bias[i]=ref::f32_to_bf16(dist(generator));require(bias[i]==encode16(mt.draw()));}
  float is=.5f,os=1.25f;Work work;
  kernel(out.data(),src.data(),bias.data(),&is,&os,m,heads,size,work);
  addBiasQKV_reference(cpu.data(),src.data(),bias.data(),is,os,m,heads,size,h,false);
  for(int dst=0;dst<n;++dst){int w=dst/(3*h),d=dst%(3*h),head=d/(3*size),q=d/size%3,k=d%size;
    int si=w*3*h+q*h+head*size+k;
    require(out[dst]==cpu[dst]);require(out[dst]==expected(src[si],bias[si%(3*h)],is,os));
  }
  require(work.calls==1 && work.words==n && work.lanes==n/4);
  std::puts("Fullshape one-call actual in-memory source+independent+RNG PASS (no artifact generated)");
}
int main(int argc,char** argv){try{
  if(argc==1)fixtures();else if(argc==2 && !std::strcmp(argv[1],"--full"))full_diagnostic();
  else if(argc==2)validate(argv[1]);else throw std::runtime_error("usage: accuracy [artifact|--full]");
  std::printf("PASS checks=%llu\n",(unsigned long long)checks);return 0;
}catch(const std::exception& e){std::fprintf(stderr,"FAIL: %s\n",e.what());return 1;}}
