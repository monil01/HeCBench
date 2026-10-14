// Independent integer neighborhood sums and correctly rounded binary32 products.
#include "boxfilter.h"
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <cstring>
#include <cmath>

static unsigned long long words=0,bytes=0;
static unsigned char average(unsigned sum,unsigned radius) {
  float reciprocal=static_cast<float>(1.0/static_cast<double>(2*radius+1));
  // Exact integer sum times binary32 reciprocal fits within binary64 precision.
  float rounded=static_cast<float>(static_cast<double>(sum)*reciprocal);
  return static_cast<unsigned>(rounded)&255;
}
static void check(std::vector<unsigned> input,int width,int height,int radius) {
  size_t n=input.size();
  const unsigned marker=0xdeadbeef;
  std::vector<unsigned> tmp(n+2,marker),out(n+2,marker),hostTmp(n+2,marker),hostOut(n+2,marker);
  std::vector<unsigned> row(n),result(n);
  float scale=1.0f/(2.0f*radius+1.0f);
  BoxFilterSerial(input.data(),tmp.data()+1,out.data()+1,width,height,radius,scale,1);
  BoxFilterHost(input.data(),hostTmp.data()+1,hostOut.data()+1,width,height,radius,scale);
  // Recompute each full horizontal window, no shared halo/production function.
  for(int y=0;y<height;++y) for(int x=0;x<width;++x) {
    for(unsigned c=0;c<4;++c) {
      unsigned sum=0;
      for(int xx=x-radius;xx<=x+radius;++xx)
        if(xx>=0 && xx<width) sum+=(input[y*width+xx]>>(8*c))&255;
      row[y*width+x] |= static_cast<unsigned>(average(sum,radius))<<(8*c);
    }
  }
  // Recompute each complete clamped vertical window, NOT a sliding recurrence.
  // Intermediate row bytes are rounded/truncated first, as in original.
  for(int y=0;y<height;++y) for(int x=0;x<width;++x) {
    for(unsigned c=0;c<4;++c) {
      unsigned sum=0;
      for(int yy=y-radius;yy<=y+radius;++yy) {
        int edge=yy<0?0:(yy>=height?height-1:yy);
        sum+=(row[edge*width+x]>>(8*c))&255;
      }
      result[y*width+x] |= static_cast<unsigned>(average(sum,radius))<<(8*c);
    }
  }
  for(size_t i=0;i<n;++i) {
    if(tmp[i+1]!=row[i] || out[i+1]!=result[i] ||
       hostTmp[i+1]!=row[i] || hostOut[i+1]!=result[i])
      throw std::runtime_error("source/math stage mismatch radius="+std::to_string(radius)+
                               " at="+std::to_string(i));
    words+=2; bytes+=8;
  }
  for(const auto *a:{&tmp,&out,&hostTmp,&hostOut})
    if(a->front()!=marker || a->back()!=marker) throw std::runtime_error("sentinel overwritten");
}
static std::string token(std::ifstream &f) {
  std::string t;
  while(f>>t) {
    if(t[0]=='#') { std::getline(f,t); continue; }
    return t;
  }
  throw std::runtime_error("independent PPM EOF");
}
int main(int argc,char **argv) {
  try {
    if(argc!=2) throw std::runtime_error("accuracy <authentic PPM>");
    unsigned w=0,h=0; auto image=loadImage(argv[1],w,h);
    std::ifstream f(argv[1],std::ios::binary);
    if(token(f)!="P6" || std::stoul(token(f))!=w || std::stoul(token(f))!=h ||
       token(f)!="255" || f.get()!='\n') throw std::runtime_error("independent header");
    for(unsigned value:image) {
      int r=f.get(),g=f.get(),b=f.get();
      if(r<0 || g<0 || b<0 || value!=(static_cast<unsigned>(r) |
          (static_cast<unsigned>(g)<<8) | (static_cast<unsigned>(b)<<16)))
        throw std::runtime_error("independent payload");
    }
    check(image,w,h,10);
    std::cout<<"authentic "<<w<<"x"<<h<<" complete row+column including edges exact\n";
    for(int radius:{0,1,2,3,10,15,16,31,63,95,119,127})
      for(int width:{1,7,63,64,65,79,129})
        for(int extra:{0,1,7}) {
          int height=2*radius+1+extra;
          std::vector<unsigned> input(width*height);
          for(unsigned mode=0;mode<4;++mode) {
            for(unsigned i=0;i<input.size();++i)
              input[i]=mode==0?0:mode==1?0xffffffff:mode==2?
                ((i&1)?0xff00ff00:0x00ff00ff):
                (((i*37+19)&255)|(((i*71+5)&255)<<8)|
                 (((i*97+3)&255)<<16)|(((i*101+7)&255)<<24));
            check(input,width,height,radius);
          }
        }
    // Unsafe inherited API paths are fail-closed, not manufactured PASS.
    std::vector<unsigned> small(32*32);
    unsigned rejects=0;
    for(int radius:{-1,128})
      try { BoxFilterSerial(small.data(),small.data(),small.data(),32,32,radius,.01f,1); }
      catch(const std::exception &) { ++rejects; }
    try { BoxFilterSerial(small.data(),small.data(),small.data(),32,20,10,1.f/21,1); }
    catch(const std::exception &) { ++rejects; }
    if(rejects!=3) throw std::runtime_error("unsafe radius/height accepted");
    std::cout<<"PASS independent box sums stage_words="<<words<<" bytes="<<bytes<<"\n";
  } catch(const std::exception &e) { std::cerr<<"FAIL "<<e.what()<<'\n'; return 1; }
}
