// Original NVIDIA/Duane Merrill redistribution notice retained in LICENSE.
#include "block.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <climits>
#include <new>
#include <exception>
#include <stdexcept>
int grid_size=1,repeat=100;bool g_verbose=false;
struct Buffers {
 int *h_in=nullptr,*h_reference=nullptr,*h_gpu=nullptr,*d_in=nullptr,*d_out=nullptr;
 ~Buffers(){delete[]h_in;delete[]h_reference;delete[]h_gpu;std::free(d_in);std::free(d_out);}
};
int CompareDeviceResults(int*h_reference,int*d_data,size_t n,int*receipt){
 int*h_data=static_cast<int*>(std::malloc(n*sizeof(int)));
 if(!h_data)throw std::bad_alloc();
 std::memcpy(h_data,d_data,n*sizeof(int));
 if(receipt)std::memcpy(receipt,h_data,n*sizeof(int));
 int retval=std::memcmp(h_data,h_reference,n*sizeof(int));
 std::free(h_data);return retval;
}
static bool Test(unsigned id,unsigned threads,unsigned items,Algorithm algorithm,FILE*capture,uint64_t&total,uint64_t&total_kernels){
 Buffers b;
 b.h_in=new_host(TILE);b.h_reference=new_host(TILE);b.h_gpu=new_host(TILE+1); // deliberately UNUSED, as source
 int aggregate=Initialize(b.h_in,b.h_reference,TILE);
 b.d_in=static_cast<int*>(std::malloc(TILE*sizeof(int)));
 b.d_out=static_cast<int*>(std::malloc((TILE+1)*sizeof(int)));
 if(!b.d_in||!b.d_out)throw std::bad_alloc();
 if(g_verbose){std::printf("Input data: ");for(int i=0;i<TILE;++i)std::printf("%d, ",b.h_in[i]);std::printf("\n\n");}
 std::memcpy(b.d_in,b.h_in,TILE*sizeof(int));
 const char*name=algorithm==BLOCK_SCAN_RAKING?"BLOCK_SCAN_RAKING":algorithm==BLOCK_SCAN_RAKING_MEMOIZE?"BLOCK_SCAN_RAKING_MEMOIZE":"BLOCK_SCAN_WARP_SCANS";
 std::printf("BlockScan algorithm %s on %d items (%d timing iterations, %d blocks, %d threads, %d items per thread):\n",name,TILE,repeat,grid_size,int(threads),int(items));
 std::fflush(stdout);
 Snapshots s;Work work;bool ok=true;uint64_t first_blocks=0,first_kernels=0;
 for(int i=0;i<100;++i){
  if(!BlockPrefixSumKernel(b.d_in,b.d_out,grid_size,threads,items,algorithm,&work))throw std::runtime_error("Invalid block kernel arguments");
  if(i==0){
   first_blocks=work.blocks;first_kernels=work.kernels;
   std::memcpy(s.warm_first,b.d_out,sizeof s.warm_first);
   std::printf("\tOutput items: ");int compare=CompareDeviceResults(b.h_reference,b.d_out,TILE,s.first_copied);
   std::printf("%s\n",compare?"FAIL":"PASS");if(compare)ok=false;
   std::printf("\tAggregate: ");compare=CompareDeviceResults(&aggregate,b.d_out+TILE,1,s.first_copied+TILE);
   std::printf("%s\n",compare?"FAIL":"PASS");if(compare)ok=false;
   std::fprintf(stderr,"Case %u warm-first actual blocks=%llu\n",id,(unsigned long long)work.blocks);std::fflush(stdout);
  }
 }
 std::memcpy(s.warm_final,b.d_out,sizeof s.warm_final);
 uint64_t warm_blocks=work.blocks;
 uint64_t warm_kernels=work.kernels;
 std::fprintf(stderr,"Case %u warm-final actual blocks=%llu\n",id,(unsigned long long)warm_blocks);
 auto start=std::chrono::steady_clock::now();
 for(int i=0;i<repeat;++i)
  if(!BlockPrefixSumKernel(b.d_in,b.d_out,grid_size,threads,items,algorithm,&work))throw std::runtime_error("Invalid block kernel arguments");
 auto end=std::chrono::steady_clock::now();
 auto elapsed=std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
 std::memcpy(s.timed_final,b.d_out,sizeof s.timed_final);
 float avg_millis=elapsed*1e-6/repeat;
 float avg_items_per_sec=float(TILE)*grid_size/avg_millis/1000.0f;
 std::printf("\tAverage kernel time: %.4f ms\n",avg_millis);
 std::printf("\tAverage million items / sec: %.4f\n",avg_items_per_sec);
 std::fprintf(stderr,"Case %u timed-final actual blocks=%llu\n",id,(unsigned long long)work.blocks);
 total+=work.blocks;
 total_kernels+=work.kernels;
 if(capture){
  CaseMeta m={id,uint64_t(algorithm),threads,items,uint64_t(aggregate),uint64_t(grid_size),uint64_t(repeat),100,first_blocks,warm_blocks,work.blocks,uint64_t(b.h_gpu!=nullptr),first_kernels,warm_kernels,work.kernels};
  bool io=std::fwrite(&m,sizeof m,1,capture)==1;
  io=(std::fwrite(b.h_in,TILE*sizeof(int),1,capture)==1)&&io;
  io=(std::fwrite(b.h_reference,TILE*sizeof(int),1,capture)==1)&&io;
  io=(std::fwrite(b.d_in,TILE*sizeof(int),1,capture)==1)&&io;
  io=(std::fwrite(&s,sizeof s,1,capture)==1)&&io;
  if(!io)ok=false;
 }
 std::fflush(stdout);return ok;
}
static bool positive(const char*s,int&n){errno=0;char*e;long v=std::strtol(s,&e,10);if(errno||!s[0]||*e||v<=0||v>INT_MAX)return false;n=int(v);return true;}
int main(int argc,char**argv){
 if(argc!=3||!positive(argv[1],grid_size)||!positive(argv[2],repeat)||uint64_t(grid_size)>UINT64_MAX/(18ULL*(100ULL+repeat))){
  std::printf("The benchmark evaluates the impacts of the number of threads per block and the number of items per thread on the performance of block-level scans\n");
  std::printf("Usage: %s <grid_size> <repeat>\n",argv[0]);std::printf("grid_size specifies the number of thread blocks");return 1;
 }
 static_assert(sizeof(int)==4,"Original int32 contract");static_assert(sizeof(Snapshots)==4*(TILE+1)*sizeof(int),"No snapshot padding");
 FILE*cap=nullptr;bool ok=true;
 if(const char*path=std::getenv("BLOCKSCAN_CAPTURE")){
  cap=std::fopen(path,"wb");if(!cap){std::perror("capture");return 1;}
  uint64_t h[8]={0x424c4b5343414e31ULL,1,uint64_t(grid_size),uint64_t(repeat),100,18,TILE,7172};
  if(std::fwrite(h,sizeof h,1,cap)!=1)ok=false;
 }
 uint64_t total=0,total_kernels=0;
 try{
  const unsigned threads[]={1024,512,256,128,64,32};
  for(unsigned algorithm=0;algorithm<3;++algorithm){
   for(unsigned shape=0;shape<6;++shape)if(!Test(algorithm*6+shape,threads[shape],TILE/threads[shape],Algorithm(algorithm),cap,total,total_kernels))ok=false;
   if(algorithm!=2)std::printf("-------------\n");
  }
 }catch(const std::exception&e){std::fprintf(stderr,"Host allocation/kernel error: %s\n",e.what());ok=false;}
 if(cap&&std::fclose(cap)!=0)ok=false;
 std::fprintf(stderr,"Completed actual block steps: %llu\n",(unsigned long long)total);
 std::fprintf(stderr,"Completed actual kernel calls: %llu\n",(unsigned long long)total_kernels);
 return ok?0:1;
}
