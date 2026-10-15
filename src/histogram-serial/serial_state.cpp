#include "serial_state.hpp"
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
static FILE* capture=nullptr;
static bool initialized=false;
static void put(const void* p,size_t size,size_t n) {
  if(fwrite(p,size,n,capture)!=n)throw std::runtime_error("histogram capture write failed");
}
static void open_capture() {
  if(initialized)return;
  initialized=true;
  const char* path=getenv("HISTOGRAM_DUMP");
  if(!path||!*path)return;
  capture=fopen(path,"wbx");
  if(!capture)throw std::runtime_error("histogram capture create failed (path must be new)");
  put("HISTv001",1,8);
}
void serial_input(const void* pixels,size_t bytes,int kind,int width,int height,int channels,int iterations,const unsigned int* gold) {
  open_capture();if(!capture)return;
  uint32_t header[10]={1,uint32_t(kind),0,uint32_t(width),uint32_t(height),uint32_t(channels),256,uint32_t(iterations),0,0};
  put(header,4,10);put(pixels,1,bytes);put(gold,4,size_t(channels)*256);
}
void serial_observe(const unsigned int* partial,const unsigned int* hist,int kind,int family,int width,int height,int channels,int bins,bool warmup,const SerialWork& work) {
  if(!capture)return;
  uint32_t header[10]={2,uint32_t(kind),uint32_t(family),uint32_t(width),uint32_t(height),uint32_t(channels),uint32_t(bins),uint32_t(warmup),0,0};
  put(header,4,10);put(&work,sizeof(work),1);
  for(int g=0;g<256;++g)put(partial+g*1024,4,size_t(channels)*bins);
  put(hist,4,size_t(channels)*bins);
}
void serial_close() {
  if(capture){FILE* f=capture;capture=nullptr;if(fclose(f))throw std::runtime_error("histogram capture close failed");}
}
