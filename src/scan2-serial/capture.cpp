// Optional actual fields only; no expected data feeds the production hierarchy.
#include "scan.h"
#include "capture.h"
#include <cstdio>
#include <cstdint>
#include <stdexcept>
void scan_capture(const float *input,const float *reference,unsigned length,
                  unsigned repeats,const ScanBuffers& buffers) {
  const char *path=std::getenv("SCAN2_CAPTURE");
  if(!path||!*path)return;
  FILE*f=std::fopen(path,"wbx");
  if(!f)throw std::runtime_error("SCAN2_CAPTURE must be a new writable path");
  const uint64_t h[7]={0x53434e32,1,length,buffers.blockSize,repeats,buffers.output.size(),4};
  bool ok=std::fwrite(h,sizeof(h),1,f)==1;
  auto field=[&](const float *data,size_t size){
    if(std::fwrite(data,4,size,f)!=size)ok=false;
  };
  field(input,length);field(reference,length);
  for(size_t p=0;p<buffers.output.size();++p){
    field(buffers.output[p].data(),buffers.output[p].size());
    field(buffers.sums[p].data(),buffers.sums[p].size());
  }
  field(buffers.temp.data(),buffers.temp.size());
  if(std::fclose(f))ok=false;
  if(!ok)throw std::runtime_error("SCAN2_CAPTURE complete field write/close failed");
}
