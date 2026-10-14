// Independent byte order-statistic oracle: no binary median/helper calls.
#include "medianfilter.h"
#include "shrUtils.h"
#include <fstream>
#include <iostream>
#include <string>
#include <stdexcept>
#include <cstring>
#include <cstdlib>

static unsigned long long pixels=0,bytes=0;
static void verify(const std::vector<unsigned int> &input,unsigned width,unsigned height) {
  const unsigned marker=0xfefefefe;
  std::vector<unsigned int> actual(input.size()+2,marker),host(input.size()+2,marker);
  MedianFilterSerial(input.data(),actual.data()+1,width,height);
  auto mutableInput=input;
  MedianFilterHost(mutableInput.data(),host.data()+1,width,height);
  if(actual.front()!=marker || actual.back()!=marker ||
     host.front()!=marker || host.back()!=marker)
    throw std::runtime_error("output sentinel overwritten");
  for(unsigned y=0;y<height;++y) for(unsigned x=0;x<width;++x) {
    unsigned expected=0;
    for(unsigned channel=0;channel<3;++channel) {
      unsigned char sample[9]; unsigned n=0;
      for(int dy=-1;dy<=1;++dy) for(int dx=-1;dx<=1;++dx) {
        int yy=static_cast<int>(y)+dy,xx=static_cast<int>(x)+dx;
        sample[n++]=(yy<0 || xx<0 || yy>=static_cast<int>(height) ||
                     xx>=static_cast<int>(width))?0:
          static_cast<unsigned char>(input[yy*width+xx]>>(8*channel));
      }
      // Insertion sort uses comparisons/rank, not production binary search.
      for(unsigned i=1;i<9;++i) {
        unsigned char value=sample[i]; unsigned j=i;
        while(j && sample[j-1]>value) { sample[j]=sample[j-1]; --j; }
        sample[j]=value;
      }
      // Source's eight search updates leave .5 for a zero median, then
      // (unsigned)(estimate+.5) returns1. All other byte ranks round exactly.
      // Preserve this proven endpoint transfer, not a wider tolerance.
      expected |= static_cast<unsigned>(sample[4]?sample[4]:1)<<(8*channel);
    }
    unsigned index=y*width+x+1;
    if(actual[index]!=expected || host[index]!=expected)
      throw std::runtime_error("median mismatch at "+std::to_string(x)+","+std::to_string(y));
    ++pixels; bytes+=4;
  }
}
static std::string token(std::ifstream &file) {
  std::string t;
  while(file>>t) {
    if(t[0]=='#') { std::getline(file,t); continue; }
    return t;
  }
  throw std::runtime_error("independent PPM EOF");
}
int main(int argc,char **argv) {
  try {
    if(argc!=2) throw std::runtime_error("accuracy <authentic image>");
    unsigned width=0,height=0;
    auto image=loadImage(argv[1],width,height);
    // Independently read all authentic payload bytes; don't trust the wrapper.
    std::ifstream file(argv[1],std::ios::binary);
    if(token(file)!="P6" || std::stoul(token(file))!=width ||
       std::stoul(token(file))!=height || token(file)!="255")
      throw std::runtime_error("independent image header mismatch");
    if(file.get()!='\n') throw std::runtime_error("independent header terminator");
    for(unsigned value:image) {
      int r=file.get(),g=file.get(),b=file.get();
      if(r<0 || g<0 || b<0 || value!=(static_cast<unsigned>(r) |
          (static_cast<unsigned>(g)<<8) | (static_cast<unsigned>(b)<<16)))
        throw std::runtime_error("independent input byte mismatch");
    }
    verify(image,width,height);
    std::cout<<"authentic image "<<width<<"x"<<height<<" allpixels exact\n";
    for(unsigned w:{1u,2u,3u,15u,16u,17u,31u,32u,33u,1919u,1920u})
      for(unsigned h:{1u,2u,3u,4u,5u,7u,8u,9u}) {
        std::vector<unsigned int> input(w*h);
        for(unsigned mode=0;mode<4;++mode) {
          for(unsigned i=0;i<input.size();++i)
            input[i]=mode==0?0:mode==1?0xffffffff:
              mode==2?((i&1)?0xff00ff00:0xffff00ff):
              (((i*37+19)&255)|(((i*71+5)&255)<<8)|
               (((i*97+3)&255)<<16)|0xa5000000);
          verify(input,w,h);
        }
      }
    // Every possible grey level, mixed channels including ignored input alpha.
    for(unsigned v=0;v<256;++v) {
      std::vector<unsigned int> input(17*5,
        v | ((255-v)<<8) | (((v*13)&255)<<16) | 0xff000000);
      verify(input,17,5);
    }
    // Exercise original packed-word float comparator without error logging:
    // exact matches plus epsilon=1: a one-unit word difference must reject.
    // Use private cwd for shrLog's source default file on these negative tests.
    unsigned ref[10000]={0},data[10000]={0};
    if(shrCompareuit(ref,data,10000,1.f,.0001f)!=shrTRUE)
      throw std::runtime_error("source comparator identical");
    if(const char *log=std::getenv("MEDIANFILTER_TEST_LOG")) {
      shrSetLogFileName(log); // never create source logger's default root file
      data[0]=1;
      if(shrCompareuit(ref,data,10000,1.f,.0001f)!=shrFALSE)
        throw std::runtime_error("source strict GV boundary");
      if(shrCompareuit(ref,data,9999,1.f,.0001f)!=shrFALSE)
        throw std::runtime_error("source strict fractional boundary");
      std::cout<<"strict source comparator boundaries PASS\n";
    }
    std::cout<<"PASS independent byte median pixels="<<pixels<<" bytes="<<bytes<<"\n";
  } catch(const std::exception &e) {
    std::cerr<<"FAIL "<<e.what()<<'\n'; return 1;
  }
}
