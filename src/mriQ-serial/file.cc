/***************************************************************************
 * (C) Copyright 2007 The Board of Trustees of the University of Illinois.
 * All Rights Reserved. Original file.cc layout with checked host I/O.
 ***************************************************************************/
#include "file.h"
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <climits>
#include <malloc.h>
#include <stdexcept>
#include <endian.h>
#if __BYTE_ORDER != __LITTLE_ENDIAN
#error Original mriQ binary data requires little-endian host
#endif
static_assert(sizeof(float)==4&&sizeof(int)==4&&CHAR_BIT==8,"original FP32/int32 ABI");
static bool finite_float(float x) {
  uint32_t bits;std::memcpy(&bits,&x,4);return (bits&0x7f800000U)!=0x7f800000U;
}
extern "C" void inputData(char* name,int* numK,int* numX,float** kx,float** ky,float** kz,
                           float** x,float** y,float** z,float** phiR,float** phiI) {
  FILE* f=std::fopen(name,"rb");
  if(!f)throw std::runtime_error("Cannot open input file");
  int nk=0,nx=0;
  bool ok=std::fread(&nk,4,1,f)==1&&std::fread(&nx,4,1,f)==1;
  if(!ok||nk<=0||nx<=0||nk>INT_MAX-1024||nx>INT_MAX-256) {
    std::fclose(f);throw std::runtime_error("invalid input dimensions/header");
  }
  long long expected=8+4*(5LL*nk+3LL*nx);
  if(std::fseek(f,0,SEEK_END)||std::ftell(f)!=expected||std::fseek(f,8,SEEK_SET)) {
    std::fclose(f);throw std::runtime_error("invalid input byte count");
  }
  float** arrays[]={kx,ky,kz,x,y,z,phiR,phiI};
  int lengths[]={nk,nk,nk,nx,nx,nx,nk,nk};
  for(int a=0;a<8;++a)*arrays[a]=nullptr;
  for(int a=0;a<8&&ok;++a) {
    *arrays[a]=static_cast<float*>(memalign(16,size_t(lengths[a])*4));
    if(!*arrays[a]){ok=false;break;}
    ok=std::fread(*arrays[a],4,lengths[a],f)==size_t(lengths[a]);
    for(int i=0;i<lengths[a]&&ok;++i)ok=finite_float((*arrays[a])[i]);
  }
  if(std::fclose(f))ok=false;
  if(!ok) {
    for(float** a:arrays){std::free(*a);*a=nullptr;}
    throw std::runtime_error("truncated/nonfinite input or allocation failure");
  }
  *numK=nk;*numX=nx;
}
extern "C" void outputData(char* name,float* real,float* imag,int numX) {
  for(int i=0;i<numX;++i)
    if(!finite_float(real[i])||!finite_float(imag[i]))throw std::runtime_error("nonfinite Q output");
  FILE* f=std::fopen(name,"wb");
  if(!f)throw std::runtime_error("Cannot open output file");
  uint32_t size=numX;
  bool ok=std::fwrite(&size,4,1,f)==1;
  ok=std::fwrite(real,4,numX,f)==size_t(numX)&&ok;
  ok=std::fwrite(imag,4,numX,f)==size_t(numX)&&ok;
  if(std::fclose(f)||!ok)throw std::runtime_error("cannot write complete output");
}
