// Test only; no new production templates. The caller retains the source's
// four data widths; expectations use independent wide integer mathematics.
#include "scan_kernels.h"
#include <cassert>
#include <cstdio>
#include <vector>
#include <cstdint>
#include <cstring>

int main(){
  uint64_t checks=0;
  for(int N:{128,256,512,1024,2048})for(int blocks:{1,2,3})for(int mode=0;mode<7;++mode){
    std::vector<char>in(blocks*N),expected(blocks*N),out(blocks*N+2,char(77));
    for(int i=0;i<blocks*N;++i){int value=mode==0?1:mode==1?100:mode==2?(i%11)-5:mode==3?(i%5)+1:mode==4?(i%N==0):mode==5?(i%N==N-1):(i%N==N/2);in[i]=char(value);}
    for(int b=0;b<blocks;++b)for(int i=0;i<N;++i){
      // Sum independently in reverse order and wide precision; low bits are
      // exact modular integer prefix, including source char wraparound.
      int64_t total=0;for(int j=i-1;j>=0;--j)total+=in[b*N+j];
      unsigned char bits=static_cast<unsigned char>(total);memcpy(&expected[b*N+i],&bits,sizeof(bits));
    }
    for(bool padded:{false,true})for(int rep=0;rep<3;++rep){
      scanBlocks(in.data(),out.data()+1,blocks,N,padded);
      assert(out.front()==77&&out.back()==77);
      for(int i=0;i<blocks*N;++i){assert(out[1+i]==expected[i]);++checks;}
    }
  }
  for(int N:{128,256,512,1024,2048})for(int blocks:{1,2,3})for(int mode=0;mode<7;++mode){
    std::vector<short>in(blocks*N),expected(blocks*N),out(blocks*N+2,short(77));
    for(int i=0;i<blocks*N;++i){int value=mode==0?1:mode==1?100:mode==2?(i%11)-5:mode==3?(i%5)+1:mode==4?(i%N==0):mode==5?(i%N==N-1):(i%N==N/2);in[i]=short(value);}
    for(int b=0;b<blocks;++b)for(int i=0;i<N;++i){
      // Sum independently in reverse order and wide precision; low bits are
      // exact modular integer prefix, including source char wraparound.
      int64_t total=0;for(int j=i-1;j>=0;--j)total+=in[b*N+j];
      unsigned short bits=static_cast<unsigned short>(total);memcpy(&expected[b*N+i],&bits,sizeof(bits));
    }
    for(bool padded:{false,true})for(int rep=0;rep<3;++rep){
      scanBlocks(in.data(),out.data()+1,blocks,N,padded);
      assert(out.front()==77&&out.back()==77);
      for(int i=0;i<blocks*N;++i){assert(out[1+i]==expected[i]);++checks;}
    }
  }
  for(int N:{128,256,512,1024,2048})for(int blocks:{1,2,3})for(int mode=0;mode<7;++mode){
    std::vector<int>in(blocks*N),expected(blocks*N),out(blocks*N+2,int(77));
    for(int i=0;i<blocks*N;++i){int value=mode==0?1:mode==1?100:mode==2?(i%11)-5:mode==3?(i%5)+1:mode==4?(i%N==0):mode==5?(i%N==N-1):(i%N==N/2);in[i]=int(value);}
    for(int b=0;b<blocks;++b)for(int i=0;i<N;++i){
      // Sum independently in reverse order and wide precision; low bits are
      // exact modular integer prefix, including source char wraparound.
      int64_t total=0;for(int j=i-1;j>=0;--j)total+=in[b*N+j];
      unsigned int bits=static_cast<unsigned int>(total);memcpy(&expected[b*N+i],&bits,sizeof(bits));
    }
    for(bool padded:{false,true})for(int rep=0;rep<3;++rep){
      scanBlocks(in.data(),out.data()+1,blocks,N,padded);
      assert(out.front()==77&&out.back()==77);
      for(int i=0;i<blocks*N;++i){assert(out[1+i]==expected[i]);++checks;}
    }
  }
  for(int N:{128,256,512,1024,2048})for(int blocks:{1,2,3})for(int mode=0;mode<7;++mode){
    std::vector<long>in(blocks*N),expected(blocks*N),out(blocks*N+2,long(77));
    for(int i=0;i<blocks*N;++i){int value=mode==0?1:mode==1?100:mode==2?(i%11)-5:mode==3?(i%5)+1:mode==4?(i%N==0):mode==5?(i%N==N-1):(i%N==N/2);in[i]=long(value);}
    for(int b=0;b<blocks;++b)for(int i=0;i<N;++i){
      // Sum independently in reverse order and wide precision; low bits are
      // exact modular integer prefix, including source char wraparound.
      int64_t total=0;for(int j=i-1;j>=0;--j)total+=in[b*N+j];
      unsigned long bits=static_cast<unsigned long>(total);memcpy(&expected[b*N+i],&bits,sizeof(bits));
    }
    for(bool padded:{false,true})for(int rep=0;rep<3;++rep){
      scanBlocks(in.data(),out.data()+1,blocks,N,padded);
      assert(out.front()==77&&out.back()==77);
      for(int i=0;i<blocks*N;++i){assert(out[1+i]==expected[i]);++checks;}
    }
  }
  printf("PASS %llu independent reverse-wide-prefix/modular-wrap/canary checks; 420width-shape-patterncases/bothvariants3reps\n",(unsigned long long)checks);
}
